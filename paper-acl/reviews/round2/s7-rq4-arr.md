# Section 7 (RQ4): ARR review, round 2

**Summary**
1. The round-1 overclaims are gone: there is no "remedy" and no equivalence reading, the registered verdicts are printed, the data are described correctly, and Swahili is flagged.
2. The eleven-language half is now sound. The fine-tune is honestly a pilot, and the text says its deciding control (M0 at a lower τ) is pending.
3. Still open: the competence alternative. The response promised a sentence (`TODO.nld.corr.acc.nine`), and the text has none.
4. New MAJOR items: the main text times only the merged M2, which is not the evaluated model, and the registered predictions are cited selectively.
5. Recommendation for this section: minor revision.

## Closure of round-1 items

| # | Item | Status | Evidence |
|---|---|---|---|
| W1 | "Remedy" | Closed | "We have no M0 at a lower threshold, the control that decides …; that sweep is pending." |
| W2 | Registered verdicts | Closed | "its rule needs the lower end above −5, so a quality loss is not ruled out"; Table 6 has an M2 − M1 column. |
| W3 | Equivalence | Closed | "the lowest lower end is −6.0 … −10.0 in Bengali"; pooled +0.5 [−1.2, +2.2]. |
| W4 | Confounds; Fig. 4 caption | Partly | Swahili is closed (caption; 3.04 vs 1.88). Competence is missing (N1). |
| W5 | Correlations | Partly | The value-picked subset is dropped, the Fisher intervals are given, and the Fayyaz comparison is fixed. Swahili is still in the ten (N1). |
| W6 | Data size | Closed | "7,206 examples (2.0 million tokens, 1.5 million model-written)"; "a quarter of the updates (0.75 epochs)". |
| W7 | Credit and magnitudes | Partly | Fu et al. are credited. Not done: the dParallel/d3LLM scale and the AUP citation. §3.3 is still missing from the reading log. I read it and the text is accurate, but Fu et al.'s LoRA covers o_proj only, at rank 128. |
| W8 | Link to the thesis | Partly | "the gain is not specific to Spanish"; the Spanish–English gap before and after tuning is not reported. |
| W9 | Wall-clock qualifiers | Closed | "matches the evaluated M2 on 123 of 200 outputs"; see N2. |
| W10 | Telugu extractor | Closed | "finds no answer in 109 and 120 of 200 outputs". |

## New problems

**N1 MAJOR: competence missing, and a disowned point kept.** The sentence is "−0.44 [−0.84, +0.26] over ten … neither show nor exclude a relation". The ten include Swahili's 2.52, which line 39 disowns. Without Telugu and Swahili, my recomputation (exploratory, Fisher intervals) gives r = −0.65 [−0.92, +0.03] between token cost and tokens per pass, and r = +0.96 [+0.80, +0.99] between AR accuracy and tokens per pass.

Fix: add "Over the nine languages without Telugu and Swahili, r is −0.65 [−0.92, +0.03] with token cost and +0.96 [+0.80, +0.99] with the AR mode's accuracy; with one model and one task we cannot tell the two apart."

**N2 MAJOR: the time is not the evaluated model's.** The sentence is "Merged into the weights, M2 takes 0.86 of M0's time". The evaluated M2, with the adapter applied at run time, takes 1.24 (`ft-es/speed/phase2-b32/speed.csv`; Appendix G): 22% fewer passes for 24% more time. Fix: "As evaluated, M2 takes 1.24 of M0's time despite 22% fewer passes. Merged into a second copy of the weights it takes 0.86 at 15.9 GiB …". Put the 1.24 in Table 6 as well.

**N3 MAJOR: predictions cited selectively.** Line 10 cites P5 but not P4: "PARD further from its AR mode in bn, sw, te than in de, es, fr, ja, zh" (`specs/nemotron_experiment/preregistration.md` §6). Under the plan's proposed rule, mean |PARD − AR| is 1.5 against 1.8 points, the opposite of P4 (it turns on Japanese and on floor effects). Appendix A item 17 says the predictions "are not scored", yet the section quotes one. Fix: score P4 and P5 descriptively in one sentence, or drop the mention of P5.

**MINOR**
- FLORES+: "we do not read its sign" treats the two scorings alike, but the first-line score rises because fewer outputs open with a label line (787 → 747). Report the extracted −0.59 [−0.92, −0.27] as a small cost, below Section 6's 1-point threshold. Give +0.15 its interval.
- Figure 4: English is hollow, but the caption reserves "hollow" for Swahili, and Spanish is a circle like the grey languages. Make English filled, give Spanish its own shape, and keep hollow for Swahili only.
- "leaves its predictions unchanged" should read "leaves each position's top token unchanged". Add: a decoding-time change to M1 reaches M2's tokens per pass.
- Print M1's English value, −0.5 [−4.5, +3.5]. In the introduction, "a loss of Spanish quality … not ruled out" should add "against M1".
- Stale text: the introduction says "7,206 Spanish prompts", but they are examples. Appendix G cites "the 6.1 million tokens of Section 7", which no longer appear there.
- "did not fall" should read "rose slightly".
- "Nine of the ten" counts Telugu, which is set aside elsewhere. My paired bootstrap supports "eight of the nine in the figure": every ratio is above English's with an interval above zero (Spanish +0.028 [+0.009, +0.049]; Swahili −0.000 [−0.029, +0.029]).
- Readability: lead the forward-pass paragraph with the result. Cut the pooled sentence (Table 23 has it). Give Spearman first, since it is the registered statistic.

**Proposed opening.** "With the weights held fixed, PARD shows no detectable accuracy loss against the AR mode in the ten languages with usable outputs (pooled +0.5 points [−1.2, +2.2]). It saves fewer passes than in English in all of them but Swahili, and least in Bengali (0.70 of the AR passes against 0.42)."

**Consistency.** The introduction, the conclusion, Limitations 5 and 11, and Appendix A agree with the section, apart from the MINOR items above.

## Scores

| Criterion | Round 1 | Round 2 |
|---|---|---|
| Soundness | 2.5 | 3.5 |
| Contribution relative to related work | 2.5 | 3.0 |
| Experimental design | 2.5 | 2.5 (same runs; H3 pending) |
| Handling of limitations | 3.0 | 4.0 |

**What I would move to the appendix:** the pooled tokens-per-pass sentence, the Telugu counts, the split of Swahili by the cap, the FLORES+ sentence, and the duplicate coefficient.

My recomputations are exploratory and unreviewed; the script is `C:\Users\cirov\AppData\Local\Temp\claude\s\256818131664\scratchpad\r2_s7_arr.py`.
