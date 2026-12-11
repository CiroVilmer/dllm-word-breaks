# Round 2, ARR reviewer: Abstract and Section 1 (with Figure 1)

**Summary**
1. All round-1 errors are closed: "ruled out", "lies in the model", "matches in eleven languages", "harmless across words", Swahili. The widening is now scoped to MGSM.
2. The intro is sound and honest. Item 2 (13 numbers) buries its point.
3. MAJOR M1: the abstract omits the null at the threshold decoder, which the intro, the conclusion and Limitations 2 state.
4. MAJOR M2: the abstract infers commit order from a share that the one-per-word rule fixes by construction.
5. Response item 9 says the intro has a machine clause; it does not. A 199-word abstract fixing M1 and M2 is at the end.

## Closure of round-1 items

| Item | Status | Evidence |
|---|---|---|
| W1 causal/equivalence | Closed | "most of the gap is not a cost of parallel commits"; "On MGSM" |
| W2 registration | Partly | "exploratory until the detector is validated"; but "registered check" for a protocol "never frozen" (Sec. 7) |
| W3 Swahili | Closed | "nine of the ten other languages, not in Swahili" |
| W4 independence across words | Closed | "can corrupt any span" |
| W5 machines | Partly | Same-machine contrasts lead item 2; the accuracy number beside them crosses machines (m1); no machine mention |
| W6 accuracy after repair | Closed | Attached to the rule, with interval |
| W7 design scope | Closed | "is the main model" |
| W8 exposure | Closed | "not detectably in relative terms" |
| W9 credit | Partly | PARD and Makarov credited; Xu and Cai's Fast-dLLM v2 rate only in Sec. 2 (acceptable) |
| W10 fine-tune | Closed | "neither ... check passes" |
| 2b order as fact | Partly | Intro: "a hypothesis"; abstract: M2 |

Closed 7, partly 4, not closed 0.

## New problems

**M1 (MAJOR).** Abstract: "...larger in Spanish by +7.75 [+6.50, +9.04], a contrast fixed before the main runs." This is the abstract's only parallelism result, at a forced k = 4 (Spanish MGSM accuracy 12.0%; 45.8% of outputs capped). Under Threshold the contrast is +0.16 [-0.20, +0.49], inside the margin. *Fix:* append "; under the model's threshold decoder it is +0.16 [-0.20, +0.49]".

**M2 (MAJOR).** Abstract: "The breaks that remain fall on words whose pieces were not committed together, which we read as an effect of commit order." The intro has the same reasoning ("98.8% ...").
- Under one-per-word, only 115 of 40,806 Spanish multi-token words have pieces committed together. At most 1.6% of the 7,072 breaks can fall on them, so the 98.8% is guaranteed.
- Order does not explain the residual either: in-order words break at 10.2 per 100 multi-token words under the rule, against 4.0 at k = 1 (Sec. 5).
- The evidence for order is at k = 1: words committed out of order are 17.8% of multi-token words and hold 60.8% of the breaks.

*Fix:* in the abstract, the k = 1 sentence below. In the intro, present 98.8% as the check that the rule worked, lead with the k = 1 rates, and add "in-order words break more under the rule than at k = 1 (10.2 against 4.0), which we do not explain."

**m1.** "no detectable change in MGSM accuracy (+4.5 [-2.5, +11.5])" is against plain Top-k, across machines. Use the same-machine placebo contrast, +7.0 [-1.0, +14.5] (`armsb.opw.score.mgsm.es`), here, in the abstract and in the conclusion.

**m2.** Abstract: "+10.0 to +15.0 ..., and it is present with one token per step". Both numbers already are L2R. The conclusion and Limitations 4 say "+10.0 to +16.5"; use one range.

**m3.** Item 3: +15.0 was "registered after the PARD gap was known"; say so. Add "PARD adds +1.5 [-2.0, +5.5]" to license "most".

**m4.** The fine-tune checks are "planned", not "registered".

**m5.** PARD "commits several tokens per step": 1.45 per pass (pooled Spanish), against 1.59 for Threshold. "Near the 0.17": PARD minus Qwen is +0.25 [+0.18, +0.33]; give the starting point, 2.53.

**m6.** "Never commits two pieces of one word": the rule reads *predicted* words, and 0.3% of words still co-commit.

**m7.** "A second model shows no detectable change" invites the conversion reading that Limitations 10 disclaims. Open with "With its weights fixed".

**m8.** The model is called "Qwen2.5-7B" in two places but is the Instruct model. NLD-3B carries the eleven languages, so it does not run "on fewer items". Fayyaz et al. used one dLLM, not "dLLMs".

**m9.** Fig. 1: "so two positions remain" blames a slot count that the neighbours fixed, which neither named mechanism measures. The L2R row is PARD at τ = 1.0, and the paper does not say so.

**Consistency:** the other shared numbers agree across sections. The order wording differs (abstract: "effect of commit order"). **Would move:** from item 2, the 98.8% share, the PARD excess and the Makarov/Hou sentence, to Sec. 5.

## Proposed abstract (199 words)

> Diffusion language models commit several tokens per forward pass; evidence on how this damages word form is English-only. With confidence-ordered decoding, Fast-dLLM v2 writes 2.36 malformed words per 100 in Spanish at one token per step, against 0.14 in English. Four tokens per step multiply both rates by 4.48 and 4.28, so the absolute rise is larger in Spanish by +7.75 [+6.50, +9.04], a contrast fixed before the main runs; under the model's threshold decoder it is +0.16 [-0.20, +0.49]. Forbidding two pieces of one predicted word in a step lowers the Spanish rate by 4.73 against a placebo, with no detectable accuracy change. At one token per step, multi-token words committed out of order (17.8%) hold 60.8% of Spanish breaks, which we read as a second mechanism. Committing only at the leftmost masked position cuts the Spanish rate from 2.53 (threshold) to 0.42 (autoregressive source model: 0.17). Decoding one token per step left to right, the Spanish-English MGSM gap is +10.0 to +15.0 points wider than the source model's, by extractor. With its weights fixed, a second model's gap does not detectably change between autoregressive and diffusion decoding. Our word-form detector and answer extractors have no human validation.

## Scores

| Criterion | R1 | R2 | Reason |
|---|---|---|---|
| Soundness | 3.0 | 3.5 | Scoped and labelled; M2 remains |
| Contribution vs. related work | 3.5 | 3.5 | Credit added; novelty holds |
| Experimental design | 3.5 | 3.5 | Same-machine contrasts lead |
| Limitations | 3.0 | 3.5 | 4.0 once M1 is fixed |
