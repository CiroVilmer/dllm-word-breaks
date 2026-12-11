# Round 2, Section 8, Limitations, Appendix: Newcomer

**Summary**
1. The conclusion now names Fast-dLLM v2, keeps its hedges and gives numbers. Every overclaim is gone.
2. Now it prints 21 numbers (intervals included) and never says what they add up to.
3. The widening reads "+10.0 to +15.0" in the abstract and introduction but "+10.0 to +16.5" in the conclusion and L4.
4. The Limitations now say how much to discount each result. The appendix contradicts Table 3, and Appendices C, F, G and H are still orphans.
5. Round-1 items: 13 closed, 3 partly closed, 2 not closed.

## Closure

| Round-1 item | Status | Evidence |
|---|---|---|
| "passes a registered test" | closed | "fixed before the main runs and exploratory until the detector is validated" |
| "removes both mechanisms" | closed | "0.42 (PARD) and 0.21 (L2R) ... against 0.17" |
| "sits in the model" / "joint training did not" | closed | "with the weights fixed ... −0.5 [−6.0, +5.5]" |
| "saving shrinks with token cost" | closed | "nine of the ten" (see M3) |
| "local", "five times", "recovers part" | closed | deleted |
| "decoder is not where the gap comes from" | closed | "PARD adds +1.5 [−2.0, +5.5]" |
| Practices: "faster"; no decoder advice | closed | "Try a frontier planner" |
| Excess already at one token per step under Threshold | partly | numbers given, reading missing (M1) |
| L10 coverage | closed | L3 |
| How much to discount | closed | L1, L2, L4–L7 |
| Fixed k first; passes ≠ time; boundaries | closed | L2, L9, L8 |
| App A: vocabulary, fine-tune verdicts, placebo, exploratory list | closed | App A opening; "M2 minus M1 is +0.34" |
| App A, model size | **not closed** | "named the 8B NLD-3B" (p. 19) |
| App B: splice, loops, validation | partly | the splice example is still constructed |
| App C–E definitions and readings | closed | except "The control used" → "The check used" |
| App G: "Data size", loss, sources | partly | Section 7 still says "(two timed passes)" |
| Fig. 4 caption; 241 vs 298 passes | closed | App F |
| Orphan appendices C, F, G, H | **not closed** | the main text cites Appendices A, B, D, E only (plus Table 23 in a caption) |

## New problems

**B1.** App C, "We computed no interval for LLaDA-8B", contradicts Table 3 ([+1.50, +2.59], [+3.41, +5.20]). Fix: "Table 3 gives its intervals."

**M1. The point is buried.** A newcomer cannot tell whether parallelism or confidence order breaks the Spanish words. Open Section 8 with:
> Under confidence-ordered decoding, Fast-dLLM v2 writes more malformed Spanish words than English ones, as our unvalidated detector counts them. The excess is there at one token per step (2.36 against 0.14 per 100 words); forcing four tokens per step makes the Spanish rise 7.75 larger [+6.50, +9.04], while the model's own threshold adds nothing to it (+0.16 [−0.20, +0.49]). Committing from the leftmost masked position brings Spanish to 0.42 (PARD) and 0.21 (L2R), near the AR model's 0.17, but none of the four planners closes the Spanish MGSM gap (15.0 to 21.0 points): it is there with one token per pass and is 10 to 15 points wider than in the AR source model.

Limitations opener: "Two limits bear on the headline: the unvalidated detector (1) and the forced k behind +7.75 (2)."

**M2 (consistency).** The widening has two ranges. Use one wording everywhere: "+10.0 to +15.0 with L2R, +13.0 to +16.5 with PARD, depending on the extractor."

**M3.** "Nine of the ten other languages ... save fewer passes" rests on ratios of means with no interval (Spanish 0.45 against 0.42). Rewrite: "NLD-3B with PARD needs 0.45 to 0.52 of the AR passes in seven languages, 0.42 in English and 0.70 in Bengali and Telugu (point values)."

**M4 (consistency).** The abstract gives +7.75 without the Threshold result that L2 says a reader needs. Add the +0.16 [−0.20, +0.49].

**Minor**
- The FD widening (a change of weights) and NLD's −0.5 (a change of decoder) share one sentence. Split them.
- Practice 1's reason is circular → "English shows almost no breaks (0.14) and would hide the Spanish ones".
- Practice 3, "at similar tokens per pass", holds on MGSM (1.76/1.71), not on IFEval (1.47/1.67).
- L1: a stricter threshold does not "bound false alarms" → "moves the contrast to +8.12".
- L7, "PARD against L2R [−2.5, +5.0]", is L2R − PARD, which is not the conclusion's +1.5. Name the quantity.
- L8: ONE-PER-WORD and RANDOM-PACED also ran at k = 4 (Table 12).
- The App D heading "Batch size, not batch composition" implies a cause, but the two runs also differ in code revision (registry note).
- "Checkpoint" means both an experiment stage and a training snapshot. Define it once.
- Stale pointers: App A, "Item 3 draws the consequence" (item 3 does not); App G, "6.1 million tokens of Section 7" (Section 7 now says 2.0 million).

## The revised paper as a newcomer

**Where I got lost.** (1) Section 3 "Statistics" gives the registration history before any result, and Section 4 repeats it. (2) Section 5's square paragraph has about twelve estimates, and its key reading comes last. (3) The Section 6 sentence "What is left after L2R bundles ..." is a fragment. (4) Section 7 reads like a second paper: two definitions of tokens per pass, pass ratios and token cost, then a fine-tune, and no bridge back.

**Three changes**
1. One story, worded the same way in the abstract, the introduction and the conclusion (the M1 text).
2. Registration out of the reading path: one sentence in Section 3, a status tag per table row (test, estimate, exploratory), and the history in App A.
3. Navigation: pointers to C, F, G and H; a four-line map at the head of the 14-page appendix; the four deviations that touch the headline first in App A; and a bridge sentence at the top of Section 7.

**Would move:** the first-line-cut paragraph of Section 6 → App C; the Makarov and Hou numbers that appear in both Sections 2 and 5 → keep them once.
