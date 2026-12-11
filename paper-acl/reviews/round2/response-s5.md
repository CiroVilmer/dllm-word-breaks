# Section 5 (RQ2): response to round 2

File: `sections/05-rq2.tex`. Words before 1426, after 1426 (`keys_used.py`), 85 keys, none missing, no TODO keys. No human has reviewed this.

## Per review item

### BLOCKER
- ARR N1, evidence N4 (planned rerun wrong): done. The text now says a planned rerun of plain Top-k at k = 2 and of PARD on a third machine will show whether machines change tokens, and that it does not rerun Threshold. It no longer says the rerun tests the confidence cells.
- Evidence N1, newcomer N2 (Spanish tokens per pass under PARD, IFEval 1.47 vs 1.46): done. "On MGSM, Spanish gets fewer tokens per forward pass than English under PARD (1.76 against 2.25), as under Threshold; on IFEval the two are equal." The wrong cross-reference to a forward-pass gap in Section 4 is gone.
- Newcomer N1, evidence N2 (registration): done. The design paragraph says the preregistration approved on 2 November set one-per-word against plain Top-k, no-adjacent-pair and the placebo at k = 4; the arms ran at k = 2 after the main runs; random-paced was added; the all-three-intervals criterion is post hoc.

### MAJOR
- Evidence N3 (l.15 "all exploratory" vs the registered FLORES+ test): done. The design paragraph says everything is exploratory except the registered FLORES+ word-break test of PARD against L2R; the frontier paragraph says "the one registered result of this section" and "beyond its registered margin". The numeric margin has no key (see Open item 2).
- ARR N2, evidence N8 (no-adjacent-pair "blind to words"): done. Reworded: it reads no boundaries but a word's pieces are adjacent, so it cuts same-word co-commits. The dose ordering of the co-commit shares (plain 42.6, placebo 33.2, random-paced 30.8, no-adjacent-pair 7.5, one-per-word 0.3 percent) is given beside the breaks per 100 words of each arm (8.83, 8.65, 7.49, 5.33, 3.91). Added that placebo and random-paced are weak doses, so their contrasts understate the word effect.
- ARR N3, newcomer N4 (order credited with the remaining breaks): done in this section. Out-of-order words hold 46.6 percent (3,298 of 7,072) of the remaining breaks, so order accounts for part of what remains and in-order words hold the larger part. The 98.8 percent share is labelled a check of the rule that says nothing about order. L2R is said not to isolate within-word order. The abstract, introduction and conclusion are other sections: they still need the wording of guide item 6.
- ARR N4 / evidence C3 (pace control): done here ("count-matched control"). Background (line 49) and the introduction still say "pace control": not my file.
- ARR N5 (registered pair): done in the design paragraph (see BLOCKER registration).
- Evidence N5, newcomer N6 (PARD "near" AR): done. Heading "L2R reaches the AR level; PARD stays above it"; L2R minus Qwen +0.05 [-0.03, +0.13], PARD minus Qwen +0.25 [+0.18, +0.33]. The opening finding uses the same reading.
- Newcomer N3 (same-machine accuracy contrast missing): done. The accuracy paragraph leads with one-per-word minus placebo on MGSM (+7.0 [-1.0, +14.5], one machine), then the cross-machine +4.5 [-2.5, +11.5], and gives both upper limits.
- Newcomer square paragraph "not closed" (too dense): done. The paragraph has six numbers: order effect per language, parallelism effect per language, the Spanish interaction (with interval) and the Spanish word-break order effect (with interval). The rest is left to Table 4 (see requests).
- Guide items 3 to 7, 13, 15: 3, 4, 5, 6, 7, 13, 15 applied as above. Item 6 uses `order.k1.*` and `order.opw.*`.
- Result first: the section opens with a "Finding" paragraph (two sentences of result, one of hypothesis); every results paragraph opens with its result.

### MINOR
- ARR N6, evidence N7 (placebo as machine-offset bound): done ("that interval bounds a machine offset only if the placebo has no effect"). Also "no English contrast against plain Top-k exceeds 0.16" now says "against plain Top-k".
- ARR N7, evidence N6, newcomer N6 (per-checked-word ratio): cut here; it stays in Section 4 (see Cut and Open item 1).
- ARR N8: scope fixed ("in Spanish" for the square reading, order effects marked as crossing machines; the unpaired-interval remark now says only k = 1 ran on the other machine). Not done: the registered k = 4 one-per-word contrast with plain Top-k and the +5.0 and +4.5 points (no verified keys found; moved to the appendix list below).
- ARR N9, evidence N12: done. The closing sentence attributes the claim about tokens per forward pass to Makarov et al. and the speedups over leftmost decoding to Hou and Kwok. The like-for-like window-8 step was not added (no length).
- Evidence N9: done (k = 1 ran on the other machine; the 10.2 versus 4.0 comparison is no longer in the text).
- Evidence N10 (word-length control for order): not done: the values are the reviewer's own, not registered. Listed in Open item 3.
- Evidence N11: done for the MGSM contrasts: both printed, no-adjacent-pair +0.0 with its interval.
- Evidence N13 (Table 4 caption wording): table request below.
- Newcomer N7 (missing readings of placebo, random-paced, k = 1 machine): done in the dose paragraph and the order paragraph.
- Newcomer N8: Figure 3 caption now names the comparator ("opw minus each other rule, so a negative value means opw breaks fewer words"), reads panel (a) and says why (b) has one row. Table 4 items: requests below.
- Newcomer N9: the "Relation to earlier work" paragraph is shorter (the Hou and Kwok figures cut) and the rerun sentence is corrected. Background line 55 to 58 says "We repeat their square": for Section 2's owner.
- Neighbour wording (abstract "near", "never commits two pieces of one word" needs "predicted", Limitation 7 sign, conclusion "similar tokens per pass" on MGSM only, Limitation 6 and Appendix A item 7 missing the k = 1 and k = 4 cross-machine comparisons): not my files; listed for the lead.

## Cut
- Per-checked-word ratio sentences (L2R and PARD ratios and the threshold point estimate).
- The k = 4 sentence (opw minus random-paced at k = 4, -4.42).
- IFEval tokens per pass under Threshold; Spanish IFEval accuracy of one-per-word; PARD minus L2R accuracy on MGSM (-1.0).
- Hou and Kwok's reported +4.4 and 0.5; the English parallelism difference and the Spanish step at one token per step.
- The claim that word form and task accuracy are "separate outcomes of the planner"; the second falsifier (L2R breaking as many as k = 1).

## Table and figure requests
- Table 4 (`tab-square`): show for MGSM the order effect, the parallelism effect and the interaction, per language, each with its interval, plus the steps (one token per step, adaptive), the machine column and the paired block; show the word-break order and parallelism effects in both languages with intervals (the text cites only the Spanish order effect). Explain "--", define "anchor", state that the English-minus-Spanish accuracy gap stays (+15.0, +18.5, +20.0), use the labels of Table 1 ("fixed/adaptive") or say they are the same, and add "MGSM and IFEval" where the k = 1 breaks are quoted (2.41 here against 2.36 in the table). The caption wording for word-break cells should read "the word-break cells of L2R, PARD and the anchor are exploratory".
- Table 4 or a small appendix table of the arms: the co-commit shares and breaks per 100 words of plain, placebo, random-paced, no-adjacent-pair and one-per-word (the text prints them), plus the k = 4 arms and the IFEval tokens per pass.
- Figure 3 (`fig3-arms`): rows labelled "one-per-word minus placebo" etc. in the lower block; the caption is in the file.

## For the appendix
- k = 4 arms: opw minus random-paced (-4.42 [-5.74, -3.15] on one machine), the registered opw minus plain Top-k at k = 4 with its machine caveat, and the MGSM changes at k = 4.
- IFEval tokens per pass for PARD and Threshold.
- Appendix A Table 7 still says "one cell on the other machine" for the rerun; it should read plain Top-k k = 2 and PARD on a third machine, no Threshold.

## TODO keys
None in the text. Proposed new keys: the registered margin of the FLORES+ test (0.25); the in-order share of remaining breaks under one-per-word (`order.opw.es.breaks` minus `.breaks.out`); the English per-checked-word rates of L2R and PARD against Qwen's.

## Open for the human author
1. Section 4 line 56 points to Section 5 for the per-checked-word ratio ("below one (Section 5)"); this section no longer reports it. Drop the pointer or restore the ratio.
2. The text says "beyond its registered margin" without the number because no key holds it.
3. The word-length control for out-of-order words (reviewer's own recomputation) is not in the text; register it if the author wants it.
4. The finding paragraph at the head repeats numbers that appear later (the one-per-word versus placebo contrast and the PARD minus Qwen difference); delete it if length forces a cut.
5. Introduction and Background still say "pace control"; abstract, introduction and conclusion still need the guide-6 wording on order (46.6 percent, "part of them").
