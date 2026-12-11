# Section 6 (RQ3): newcomer review, round 2

**Summary**
1. Most of round 1 is fixed: one definition of gap and extra gap, the NLD-3B reference stated, a like-for-like decoder contrast, an additive accounting, and refutation conditions.
2. New contradiction: the text calls +15.0 (L2R, standard extractor) registered, and Table 5 marks it exploratory.
3. The FLORES+ share (0.05) is reported although its denominator disappears once the translation is scored.
4. The new +13.5 brings back the weights-against-decoder comparison that round 1 removed.
5. The result is buried in sentence 12 of the control paragraph. The abstract quotes +10.0 to +15.0; the conclusion and Limitation 4 quote +10.0 to +16.5.

## Round-1 items

| Item | Status | Evidence |
|---|---|---|
| 1a NLD-3B reference stated | closed | "The reference is the same weights in AR mode" |
| 1b like-for-like contrast | closed | "+3.0 [−1.0, +7.0] with the same extractor" (see N9) |
| 1c drop "joint training protects" | closed | "One reading, a hypothesis ... We cannot test it" (see N3) |
| 2 one name per quantity | partly | defined once, but "the widening" (5×) is an undefined synonym; defined "on MGSM", then reused for IFEval and chrF++ |
| 3a why switch extractor | closed | "which the NLD-3B rows need"; caption "163 of 200" |
| 3b headline planner | not closed | the Question frames PARD (20.0) and the abstract uses L2R; no sentence chooses |
| 3c four extra gaps in Table 5 | closed | both blocks |
| 3d reading of two extractors | partly | numbers given, reading missing: "We therefore do not compare the English scores" |
| 4a answer with the interaction | closed | "The part that depends on the planner is +1.5 [−2.0, +5.5]" |
| 4b "200 MGSM items alone" | closed | "Both intervals contain zero and the threshold" |
| 4c accounting | closed | "Of the 20.0 points ... 3.5 ... +15.0 and +1.5" |
| 5a real third hypothesis | closed | "Mask context" (see N8) |
| 5b Vu et al. scoped | closed | "mT5 tuned on English summarization" |
| 5c Spanish link, objective | closed | "only if it costs Spanish more" |
| 5d refutations | closed | one per hypothesis |
| 5e FLORES+ as a result | partly | no reading, no example, "translation line" undefined |

## New problems

**N1 BLOCKER.** "+15.0 ... under L2R (a registered estimate ...)" against the caption "All estimates are exploratory except the one marked †", where † marks +16.5 only. The preregistration (`specs/comparison_experiment/checkpoint-4/preregistration.md` l.66, l.287) registers G(PARD) = interaction + G(L2R). *Fix:* add † to +15.0; in the caption write "except the two marked †"; in the text write "(both registered, after the PARD gap was known)".

**N2 MAJOR.** "0.05 [0.02, 0.10] on FLORES+" is +0.23 divided by the first-line extra gap of +4.28. Scored on the translation, that extra gap is −0.41 [−1.12, +0.28]. *Fix:* drop the FLORES+ share, or add "over a first-line extra gap that vanishes when the translation is scored". Label the FLORES+ contrasts +0.40 and +0.23 as "first-line".

**N3 MAJOR.** "The widening of Fast-dLLM v2 exceeds the change of NLD-3B by +13.5 ... (a change of weights against a change of decoder)." The parenthesis concedes the number has no reading, yet the hypothesis that follows seems to rest on it. *Fix:* delete the sentence.

**N4 MAJOR, consistency.** The abstract reads "+10.0 to +15.0"; the conclusion and Limitation 4 read "+10.0 to +16.5". *Fix:* use the L2R range (+10.0 to +15.0) everywhere, since the claim is "present with one token per pass". This also closes 3b.

**N5 MAJOR, buried result.** The control paragraph holds 14 sentences, five contrasts and a word-break contrast unrelated to accuracy (+0.47). *Fix:* open with the sentences below, and move +0.47 and the FLORES+ contrasts to the FLORES+ paragraph.

**MINOR**
- N6. "What is left after L2R bundles the weights, ... and our design cannot separate them." is not a sentence. → "The extra gap under L2R bundles three changes our design cannot separate: the converted weights, the diffusion objective and the block attention." Use the same three names in the hypotheses paragraph.
- N7. → "Under both extractors Spanish falls and its interval excludes zero, while the English change contains zero and changes sign, so the extra gap is a Spanish loss."
- N8. The mask-context paragraph gives the mechanism but no claim. Add: "if this costs Spanish reasoning more, it explains part of the extra gap."
- N9. "the analogue of L2R to PARD": AR to PARD also contains the switch from AR to diffusion. NLD-3B L2R to PARD is +1.0 (my arithmetic, no key); use it, or write "closest analogue".
- N10. Close the FLORES+ paragraph with its reading ("scored on the translation, there is no extra gap; the registered contrasts are unchanged"), define "translation line", and point to the Appendix C example.
- N11. "an average that is not lower at 7B and a reversed IFEval order at the smaller model size" → "Fast-dLLM v2's average is not lower at 7B, and at 1.5B it scores higher on IFEval."
- N12. Change the heading "unchanged within its interval" to "no detectable change", the abstract's words. Limitation 4 says "sign, not size", while the section makes an accounting by size: add "the size depends on the extractor".
- N13. Table 5 can be read on its own and is fine in grayscale. The two blocks print signs differently ("3.5" against "+8.5"), and the table floats past the end of the section. Limitation 7 calls [−2.5, +5.0] "PARD against L2R", but that interval is L2R minus PARD.

## Proposed opening

> Fast-dLLM v2 with PARD scores 20.0 MGSM points lower in Spanish than in English; its AR source model, Qwen2.5-7B-Instruct, has a gap of 3.5 (standard extractor). The extra gap is already +15.0 points [+6.5, +23.5] when Fast-dLLM v2 commits one token per pass (L2R), and parallel commits add +1.5 [−2.0, +5.5]; with the final-answer extractor the L2R extra gap is +10.0 [+1.5, +18.5]. NLD-3B shows no detectable change of its gap between AR and diffusion modes (−0.5 [−6.0, +5.5]), and we cannot tell which part of the conversion causes the widening.

## Would move to the appendix

The FLORES+ word-break contrast, the extractor-disagreement counts, the token-cap sentence, and most of the FLORES+ paragraph (keep one sentence).

*Status:* the +1.0 in N9 is my arithmetic on table cells. No human has reviewed this review.
