# Section 4 (RQ1): Newcomer review, round 2

**Summary**
1. Round-1 required changes: three closed (R1, R2, R3) and two partly closed (R4, R5).
2. The section is followable, but its answer sits in sentences 8 and 9 of an 11-sentence paragraph, after the rule, the standard error and the registration history.
3. The Threshold result (+0.16, inside the margin) appears without saying that Threshold commits far fewer tokens per pass than k = 4. Figure 2a holds the counter-evidence (k = 2), and the text does not use it.
4. The 2.2 "fragility" ratio includes a detector-coverage factor of about 1.6, and the text never multiplies the parts out.
5. The registration history is told five times in two pages. The Figure 2 caption lost its reading.

## Closure of round-1 items

| Item | Status | Evidence |
|---|---|---|
| R1 upper bound; k = 4 shares | Closed | Clause gone; "23.1% in Spanish and 3.0% in English" (k = 4 keys). |
| R2 FLORES+, signs, clash with §5 | Closed | "-6.49 [-7.69, -5.28]"; "changes by -49.5 points in Spanish and -35.0 in English"; §5 now limits itself to "Under a fixed k". |
| R3 rule; exploratory label | Closed | "No if the 90% interval lies inside the margin ..., Yes if the 95% interval lies above zero"; "our registration makes the label exploratory". |
| R4 k = 1 breaks; "dose" | Partly | "Dose" is gone, and the text now gives 3.53 / 3.52 and the AR floor. It still does not say why a decoder with no joint commits breaks 2.36 words per 100. The only pointer is "Section 5 asks why" at L5. |
| R5 captions | Partly | Table 3 caption: closed. Figure 2 now has a legend, both diamonds labelled and panel titles, but its caption states no reading (round 1 had one) and does not say why x is below k. |

Missing steps from round 1: A, C, D, E, G, H and I are closed; B is partly closed (8.66 is given without a reading); F (pieces per multi-token word) was not addressed.

## Proposed opening

Replace the heading "Two facts" (L18) with the intro's heading and give the answer first:

> **Spanish starts higher and rises more in absolute terms.** With confidence-ordered decoding, Fast-dLLM v2 breaks 2.36 Spanish words per 100 at one token per step, against 0.14 English words. Four tokens per step multiply both rates by about 4.4, so the Spanish rate rises 7.75 more per 100 words [+6.50, +9.04]. This is the contrast we fixed before the main runs, and it stays exploratory until the detector is validated. Under Threshold, the adaptive rule of Fast-dLLM v2, the same difference of rises is +0.16 [-0.20, +0.49].

The rule, the standard error and the relative scale follow as support.

## New problems

**N1 MAJOR: the Threshold result has no parallelism caveat (L65).** The text says "the contrast with k = 1 is +0.16 ... inside the margin". Threshold commits 1.59 / 1.64 tokens per pass, less than half of what k = 4 commits, so a reader takes this as "less parallelism, less damage", and Limitations 2 supports that reading. Fix: add "At about 1.9 tokens per pass (k = 2) the Spanish rate is already 8.66. Threshold, at 1.6, stays at 2.53, near its k = 1 level, so tokens per pass alone do not set the rate." Register `tpf.pooled.k2.*`.

**N2 MAJOR: "fragility" mixes in what the detector checks (L80–84).** The text says "fragility is the break rate per such word" and reports 2.2 [1.7, 3.1]. Of that 2.2, a factor of 88.0/55.5 = 1.59 is detector coverage; only 1.42 (no interval) is breaks per checked word. Fix: "17.4 ≈ 7.7 (exposure, 23.1/3.0) × 1.6 (the detector checks 88.0% vs 55.5% of multi-token words) × 1.4 (breaks per checked word)." Define fragility per checked word, and replace "an excess of similar size" with "a ratio of 1.33".

**N3 MINOR: registration history told five times.** It appears in §3, at L24, L68 and L75, and in the Table 3 caption. §3 (L395–415) repeats the rule, "0.653" and "No was out of reach" one column before §4 does. Fix: keep them in §4 only, cut §3 to a pointer, and drop the history clauses at L24 and in the caption.

**N4 MINOR: no reading after the sensitivities (L64).** Add "Both stay above the margin, so the contrast does not depend on the pairs with loops or truncation", and after 8.66, "so most of the Spanish rise happens by k = 2".

**N5 MINOR: dangling pointer.** §5 L117 says "the language gap in forward passes (Section 4) stays". But §4 now shows only 1.59 vs 1.64 tokens per pass for Threshold, which is almost no gap. Fix: in §4, add "on MGSM, 1.71 in Spanish and 2.44 in English (Figure 2b)".

**N6 MINOR: "below one" without its caveat (L85).** §5 adds the caveat that both frontier rates are near the false-alarm level. Fix: drop the L2R/PARD sentence from §4, or copy that caveat.

**N7 MINOR: +0.16 is named three ways.** "Contrast with k = 1" (§4), "same contrast" (intro), "the rise" (conclusion, Limitations 2). Fix: "the Spanish-minus-English rise from k = 1 to Threshold" in all of them.

**N8 MINOR: "8.66 at k = 2" vs §5's 8.83.** The two use different benchmarks. Fix: add "pooled over the three benchmarks".

**N9 MINOR: Figure 2 caption.** Append: "(a) Spanish rises from 2.4 to 10.6, mostly by k = 2; English stays below 1; Threshold sits at the k = 1 rate. (b) Spanish falls further; Threshold commits 1.7 tokens per pass in Spanish and 2.4 in English. x is below k because [reason]; the k = 2 word-break cell has no interval."

**N10 MINOR: wording.**
- L26: change "Spanish already breaks" to "Fast-dLLM v2 already breaks more Spanish words".
- L68: change "descriptive guard" to "descriptive checks".
- L65: change "the parallel decoder of FDv2" to "the threshold rule of Fast-dLLM v2 (τ = 0.9)".
- L74: change "it runs k = 2 against k = 4" to "for NLD-3B we compare k = 2 with k = 4".
- L28: change to "a wrong token in an English word more often forms a real word, which the detector misses".
- Table 3 floats to page 8, inside §5.

## Consistency

The abstract, intro, §4, conclusion and Limitations agree on 2.36 / 0.14, +7.75 [+6.50, +9.04], "fixed before the main runs", "similar factor" and the exploratory label. They disagree only where noted in N3, N5 and N7. Outside §4: the abstract says "+10.0 to +15.0", while the conclusion and Limitations 4 say "+10.0 to +16.5".

What I would move: the sensitivities to Appendix B, the L2R/PARD sentence to §5, and the registration history to Appendix A.
