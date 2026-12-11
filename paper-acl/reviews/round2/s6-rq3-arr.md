# Section 6 (RQ3), ARR review, round 2

Role: ARR reviewer. Line numbers refer to `reviews/material/06-rq3.txt`.

## Summary

1. The main claim is now sound. L2R keeps an MGSM gap of 18.5 points at one token per pass, PARD adds +1.5 [-2.0, +5.5], and l. 9 says what L2R bundles.
2. The section now states the registration timing, the MGSM-only scope, both extractors and both kinds of reference, and words every cause as a hypothesis with a refutation condition.
3. It has three new errors: the "analogue" in l. 68, the FLORES+ share in l. 21, and the † status in Table 5.
4. l. 31 gives the extractor numbers but no reading of them. The result that holds under both extractors is a Spanish loss of 11 to 14 points.
5. The section is honest but hard to read. The control paragraph carries about 25 numbers from three benchmarks and gives its conclusion only in its last two sentences.

## Closure of round-1 items

| Item | Status | Evidence |
|---|---|---|
| W1, "planner does not explain" (B) | Closed | l. 16 (MGSM-only +1.0 [-2.5, +5.0]), l. 21 (share 0.09), l. 23-24 "not a cost of parallel commits... small and uncertain". The abstract, introduction and conclusion match. |
| W2, NLD-3B and joint training (B) | Closed, new N1 | l. 67 "excludes one above +5.5"; l. 69 "a change of weights against a change of decoder"; l. 71 "We cannot test it". |
| W3, extractors (M) | Partly | l. 20, 28, 30, 31 and l. 13 give the numbers and the timing. The reading (N4) and the right † (N3) are missing. |
| W4, hypotheses and citations (M) | Closed | l. 77, 78, 82, 86-88. Residue: N7. |
| W5, FLORES+ (M) | Closed, new N2 | The rescoring comes first (l. 95), and the scope is stated (l. 33-34). |
| W6, truncation (M) | Partly | l. 35 discloses it but does not recompute (a CPU job; the final-answer lower bound is +1.5). |

## New problems

**N1 (BLOCKER), l. 68: "this change of decoder is the analogue of \ltr to \pard".** By l. 12, L2R and PARD differ "only in tokens per pass". Going from NLD-3B AR to PARD also changes the decoding mode. The like-for-like row is NLD-3B L2R to PARD: +1.0 (my arithmetic from Table 5; no interval in the registry). **Fix:** "The analogue of \ltr to \pard is \nld \ltr to \pard (+1.0 [paired CI]); \nld AR to \ltr (-1.5 [-7.0, +4.5]) has no \fdv counterpart." Then cite AR to L2R under the mask-context hypothesis (l. 86-88). It is an indirect check on another model, so l. 89 should mention it.

**N2 (MAJOR), l. 21: "and 0.05 [0.02, 0.10] on FLORES+".** The share is I / G(PARD), where G(PARD) = +4.28 under the first-line cut (`decomposition.csv`). On the translation line G(PARD) is -0.41 [-1.12, +0.28] (l. 95), so this denominator is an artefact. Next to the MGSM share, the number reads as corroboration. **Fix:** move it to the last paragraph, labelled "registered, on the first-line score; undefined once the translation is scored", or drop it.

**N3 (MAJOR), caption: "exploratory except the one marked †".** l. 20 calls both +16.5 and +15.0 "a registered estimate". The registration covers the whole decomposition (`preregistration.md` l. 66), and L2R is "this checkpoint" (l. 38-40 of that file). So the estimate that was actually prospective, +15.0, is the one left unmarked. **Fix:** mark +15.0 with † too, and note that G(PARD) was observed before the registration.

**N4 (MAJOR), l. 32: "We therefore do not compare the English scores".** The sentence before it does compare them. **Fix:** "Under both extractors the widening is mainly a Spanish loss (-11.0 and -14.0, intervals below zero). The English change contains zero and flips sign with the extractor, so the size of the widening depends on the extractor through English."

**N5 (MINOR), wording.**
- l. 9 is not a sentence: "The gap that remains under \ltr bundles the weights, the diffusion objective and the block attention, which our design cannot separate."
- l. 17: the pooled interval is mostly IFEval, so "because MGSM alone" is not the reason. Write "as the registration expected".
- l. 19 repeats Section 5, l. 51: cut it.
- l. 78: "does not" → "rarely does (\qwen not scored)".
- l. 79: "on the reasoning" → "not through the language of the answer".
- l. 93: "shortens 18.3%" → "changes 18.3% of the outputs".
- l. 96: add the reading, that the first-line +4.05 comes from preambles.
- "Widening" (l. 33, 67, 69) is a third name for the extra gap.

**N6 (MINOR), l. 6 and Table 5.** "Close to the English ones" hides an excess of +0.33 [+0.27, +0.40], and the abstract compares with \qwen (0.17). Also, the standard-extractor columns print no signs, so l. 29 reads "18.5 and +18.5".

**N7 (MINOR), l. 83.** Add to `group1-reading.md` and cite the next-token baseline on GSM8K, the English source of MGSM (84.1 against 83.7, Fast-dLLM v2 Table 1).

## Consistency with neighbours

- The abstract and intro give the range "+10.0 to +15.0" (L2R). The conclusion (l. 10) and Limitation 4 give "+10.0 to +16.5". Pick one.
- Limitation 4 reads "the sign..., not its size", yet l. 22 reads size (20.0 = 3.5 + 15.0 + 1.5). Name the extractor there and add 8.5 + 10.0 + 3.0 for the final-answer extractor.
- The first-line cut also affects Section 4's FLORES+ difference (-6.49 chrF++). At k = 4 it changes 31.2% of Spanish and 19.6% of English outputs. Section 4 needs the rescored value or a pointer to this section.
- Table 4 puts \qwen, \ltr and \pard on VM 2, and the PARD replicate was 400 of 400 identical. One clause at l. 20 would say that this section escapes Limitation 6.

## Proposed opening of the control paragraph

"With one token per pass, \fdv keeps a Spanish MGSM gap of 18.5 points, against 3.5 for \qwen; \pard adds +1.5 [-2.0, +5.5]. So most of the gap is not a cost of parallel commits: it comes with the conversion, whose weights, objective and block attention our design cannot separate." The registration and the other numbers follow; the FLORES+ tests move to the FLORES+ paragraph. What I would move out: l. 19, the FLORES+ share, and the disagreement counts (to Limitation 4).

## Scores

| Criterion | R1 | R2 |
|---|---|---|
| Soundness | 2.5 | 3.5 (N1 to N3) |
| Contribution relative to related work | 3.0 | 3.0 |
| Experimental design | 3.0 | 3.0 (no new control) |
| Handling of limitations | 2.5 | 4.0 |
