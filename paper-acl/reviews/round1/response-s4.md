# Response to round 1: Section 4 (RQ1)

File: `sections/04-rq1.tex`. Reviews: `s4-rq1-arr.md`, `s4-rq1-evidence.md`, `s4-rq1-newcomer.md`. Synthesis: A.4, A.0, Part C.
Word count by `keys_used.py`: before about 700, after about 1,070 (+53%). The overflow comes from required content (items 1, 2, 3, 9, 12, 17, 18); see "For the appendix" for what can leave the main text if the lead needs space (the probe paragraph, about 100 words, and the other-models paragraph, about 70, are the first candidates).
No human has reviewed any number or sentence here.

Section changes in one paragraph: the section is reframed by guide item 2. It states two facts (a Spanish baseline at k = 1 under confidence order; a larger absolute rise with a similar relative rise), keeps the registered Yes verdict with its exploratory label, treats k = 4 as a probe with the Threshold contrast as the operating point, reports FLORES+ beside MGSM and IFEval, rewrites the exposure paragraph on the checked-word denominator, and calls LLaDA and NLD-3B non-replications. The heading is now "Does Parallel Decoding Break More Spanish Words?" (E5 of the synthesis; see Open items).

## BLOCKER and MAJOR items (A.4)

1. **B, X1 registration. Done.**
   - "The contrast we fixed before the main runs" (l.8).
   - The rule is stated with its two interval levels and the margin.
   - "The contrast meets the registered Yes rule ... our registration makes the label exploratory", with the pooling history in one clause and a pointer to Appendix A.
   - "survives its test" removed.
   - "(descriptive, no test planned)" for LLaDA removed: the section now says the checkpoint plan restricted the registered contrast to FDv2.
   - Table 3 caption: see requests.
2. **B, "not preregistered" and "MGSM only". Done.**
   - New heading "Task scores fall further in Spanish on MGSM and FLORES+, not detectably on IFEval".
   - Text says the score contrasts were registered in the frozen preregistration and that the checkpoint plan made them a descriptive guard.
   - FLORES+ from `c1.flores.*` (-6.49 [-7.69, -5.28]).
   - Sign wording fixed (each language's change, then the difference).
   - Extractor named for MGSM.
   - Not done: a statement on whether chrF++ differences are comparable across target languages (no evidence either way; the contrast compares each language's own change).
3. **B, X12 "upper bound". Done.** The sentence is gone. The paragraph now says the detector checks 88.0% of Spanish and 55.5% of English multi-token words (`c2.checked.share.k4.*`) and reports the per-checked ratio.
4. **B, k = 1 shares with k = 4 rates. Done.** Uses `c2.share.k4.*` (23.1 and 3.0).
5. **B, S4 against S5 l.75. Partly done.**
   - S4 now speaks of k = 4 and of the Threshold contrast on word breaks.
   - I removed the MGSM accuracy-under-Threshold sentence (-6.0 [-13.5, +1.5], `sq.parconf.*`) to save words; it is Section 5's, and Section 5 must say "at the parallelism of Threshold" (another agent's file).
6. **B, X10 resamples. Done with a TODO key.** The paragraph says the per-multi-token intervals use `\N{TODO.design.c2.resamples}` resamples. Single-cell intervals being unpaired is not said here (Section 3's job).
7. **B, Fig. 2 caption claims. Done in the caption text** (it lives in the section file): intervals "per cell", "the k = 2 word-break points have none", x "measured on the items of each panel".
8. **M, registered decision rule. Mostly done.** No (90% inside margin), Yes (95% above zero), Reverse, inconclusive; "No was out of reach" with the standard error (0.653); each benchmark's interval "lies above the margin".
   - Not done: why the margin is 1 (no source for the choice; asked of the author).
9. **M, prediction not mechanism. Done.**
   - Opening sentence is the descriptive question ("Section 5 asks why").
   - Relative scale: `rel.pooled.k4k1.*` (4.48, 4.28, ratio 1.05 [0.64, 1.67]).
   - `mech.k4.*.breaks.notco.share` (17.8% and 21.7%).
   - Not done: why the additive scale was registered (no source). The text does not claim a reason.
10. **M, why words break at k = 1. Done.** The first fact; the AR floor is given (0.17 and 0.24); no joint commits exist at k = 1. Section 5 is named as the place that looks at where those breaks fall.
11. **M, detector bias. Partly done.**
    - AR floor given.
    - One sentence on a possible recall asymmetry, worded as a bias we cannot test.
    - Section retitled.
    - Not done: the Spanish false alarms (enclitics, names) and the comparison with Xu and Cai's English rates (no key, different task).
12. **M, exposure and fragility. Done, with limits.**
    - k = 4 shares; 17.4 with its interval; fragility defined.
    - Per-multi-token ratio at k = 1 (2.3 [1.6, 3.4]) and k = 4 (2.2 [1.7, 3.1]).
    - Per-checked ratios 1.42, 1.33, 1.32 at k = 4, k = 1 and Threshold, with the statement that they have no intervals; L2R and PARD per-checked ratios (0.32 [0.19, 0.63], 0.44 [0.29, 0.72]) are below one.
    - The competence confound is stated as not controlled.
    - Paragraph retitled "Exposure and fragility (exploratory)".
    - Not done: a matched-confidence analysis (needs a run over the stored `min_conf`) and intervals for the k = 1, 2, 4 and Threshold per-checked ratios. k = 2 (1.72) is not in the text.
13. **M, "disappears". Done.** Replaced by the L2R and PARD per-checked ratios with intervals, "below one". The k = 1 versus L2R contrast is implicit in the sentence order.
14. **M, "pays in passes instead". Done by deletion.**
    - The claim "under a fixed dose Spanish pays in quality, under an adaptive rule in passes" is gone.
    - The pass-ratio numbers are not in the text (see "For the appendix": `fpw.ratio.*` per benchmark: 1.11 to 1.56 on MGSM, 1.38 to 1.57 on FLORES+, 1.23 to 1.17 on IFEval; pooled 1.22 to 1.28; k = 4 1.46).
    - No paired interval exists for the change (B47 not registered).
15. **M, X15 fixed k is not the operating point. Done.** Paragraph "A fixed k is a probe": Spanish MGSM 12.0%, Threshold contrast +0.16 [-0.20, +0.49] (`t37thr.pooled.*`), inside the margin, exploratory. The per-benchmark `t37thr.*` values are not in the text.
16. **M, IFEval "do not differ". Done.** "We detect no difference (+2.4 [-3.9, +8.8])". The registered-rule label (Inconclusive, CI90 [-2.9, +7.7]) is not stated.
17. **M, other models. Done, except the NLD FLORES+ row.**
    - "Not replications": different window, subset, batch size, no k = 1 for NLD-3B, restricted registered contrast.
    - "First sign that the model matters" removed.
    - LLaDA counts (50 and 240) and batch 1 given.
    - The NLD-3B level numbers (2.78 vs 0.49) and the 7.24 comparison were dropped as weakly interpretable.
    - Not done: NLD FLORES+ preamble caveat (the reviewer's 58% / 27-40% come from a crude heuristic and have no key). Requested for Table 3 below.
    - Xu and Cai credit stays in Section 2.
18. **M, robustness of the k = 4 probe. Mostly done.**
    - Loops 28.3 / 16.7%; cap 45.8 / 30.0% (`trunc.pooled.k4.*`, so truncation differs by language).
    - Sensitivities: loop-free +10.43 [+8.42, +12.50]; untruncated +7.47 [+6.88, +8.07].
    - The Spanish rate at k = 2 (8.66) is in the main text; the k = 2 contrast (+6.01) stays in Appendix B.
    - Not in the text: non-repeated-word sensitivity (about +12.2; no key), `c1.mgsm.diff.notrunc` (-25.3 [-40.2, -9.2], 87 pairs).
    - Moving k = 2 fully into the main text is a human decision (E8).
19. **M, k = 8. Pointer only.** One clause with the loop rates is not in the text; the sentence points to Appendix B for the k = 8 results. The section does not report -0.53 [-1.00, -0.03]. See "For the appendix".
20. **M, Table 3. Requests only** (below).
21-27. **Minor.**
    - 21 "dose" dropped; now "the same number of tokens per step", with the realized 3.53 and 3.52 (done).
    - 22 formula: described in words ("rise ... Spanish minus English, pooled ... as a ratio of sums"); "IFEval supplies most of the words" removed to save space (done in words, not with a formula).
    - 23 sign wording (done); extractor named (done).
    - 24 Threshold definition (done, "every position whose confidence exceeds 0.9 ..." was shortened to the role: "the parallel decoder of FDv2"; the exact rule is in Section 2).
    - 25 slogans removed (done); the 200 + 962 + 463 versus 491 reconciliation is a Table 3 caption request.
    - 26 Fig. 2: x per panel and k = 2 without bars (done in caption); legend, k labels in (b), diamond labels are figure requests.
    - 27 Table 3: requests.

## A.0 items that touch Section 4

- X1: done (item 1).
- X10: done with TODO key (item 6).
- X12: done (item 3).
- X13: MGSM extractor named in the text and in the Fig. 2 caption. Fig. 2(b) itself should carry it in its panel title (request).
- X15: done (item 15).
- X9/X14: the section does not state any order mechanism; it points to Section 5.

## Part C items

- C.1 / C.2 dev. 8 (Q3a.1 registered, reported as descriptive): the text now says so. Appendix A line 21 still says "We did not register: the score contrast between k = 1 and k = 4" and must change.
- C.2 dev. 3, 7, 10 (pooling, LLaDA leaving the family): said in one clause in the text; Appendix A must list them.
- Registry status: `c1.*` keys are labelled "exploratory" in the registry, while the text says the score contrasts were registered and then reduced to a descriptive guard. The lead should decide the label.

## Table and figure requests

**Table 3 (`tab-contrast`)**
- Caption: "Rise in word breaks per 100 words when a confidence-ordered planner commits more tokens per step, in Spanish (es) and English (en), and the difference of the two rises (es minus en) with its 95% interval. Spanish rises more in every row and no interval includes zero. The first row is the contrast fixed before the main runs; its label is exploratory because the detector has no human validation (Appendix A). The frozen preregistration had set the three FDv2 benchmark rows and the two LLaDA rows as separate registered contrasts; the checkpoint plan pooled the FDv2 rows and left LLaDA out. The other rows are descriptive. The models differ in window, batch size and tokenizer, so sizes are not comparable across them. IFEval leaves out `\N{t37.excluded}` pairs that ask for another response language (`\N{n.mgsm}` + `\N{n.flores}` + `\N{n.ifeval.wb}` pairs pooled). LLaDA ran on a seeded subset at batch size `\N{design.llada.batch}`."
- Columns: add "Window" (FDv2: sub-block 8, `design.fd.subblock`; NLD-3B: block 32, `nld.design.block`; LLaDA: none) and realized tokens per pass for each language (`tpf.pooled.k1.*`, `tpf.pooled.k4.*`; `llada.<b>.low.<l>.tpf`, `llada.<b>.high.<l>.tpf`; `nld.tpf.k2.<b>.<l>`, `nld.tpf.k4.<b>.<l>`).
- Header "Spanish minus English" becomes "Difference (es - en)". Row label "All three (registered)" becomes "Pooled, 3 benchmarks (registered)".
- Optional rows for FDv2: `k = 1 -> k = 2` from `t37k2.<scope>.{est,ci,pairs}` and `k = 1 -> Threshold` from `t37thr.<scope>.{est,ci,pairs}` (exploratory).
- Drop the NLD-3B FLORES+ row, or footnote it: the reviewer's heuristic says most Spanish outputs are English preambles or very short (not verified; no key). If kept, register `nld.flores.pre.share` first.

**Figure 2 (`fig2-dose`)**
- Panel titles: (a) "Word breaks per 100 words, three benchmarks pooled"; (b) "MGSM accuracy (%), standard extractor, exploratory".
- Label both Threshold diamonds in each panel; add k labels to (b); add a legend: circles Top-k (k = 1, 2, 4), diamonds Threshold.
- Say in the panel (a) note that English bars are smaller than the markers.
- No k = 8 point (it goes to the appendix, item 19).

## For the appendix

- App A: Q3a.1 was registered (replace "We did not register: the score contrast ..."); pooling and the LLaDA exclusion; the C2 intervals use 4,000 resamples and single-cell intervals are unpaired; the DT5 truncation sensitivity is now reported in Section 4 (`t37notrunc.*`); k = 8 was a registered secondary.
- App B (detector): k = 8 contrast (`t37k8.pooled.*` -0.53 [-1.00, -0.03]), its rates (`wb.pooled.k8.es/en`), loops (`loop.pooled.k8.*`, `loop.pooled.k2.*`) and repeated words (`rep.pooled.k2/k8.*`); the k = 2 contrast `t37k2.pooled.*`; non-repeated-word sensitivity; the AR floor by language with intervals (`wb.pooled.qwen.*.ci`).
- Appendix on benchmarks: truncation by benchmark (`trunc.<b>.k{1,4}.<l>`); relative scores (`rel.<b>.k4.<l>`, `rel.<b>.k4k1.*`); `c1.mgsm.diff.notrunc` (-25.3 [-40.2, -9.2], 87 pairs); forward passes per word and the es/en ratio by benchmark (`fpw.*`, `fpw.ratio.<b>.{k1,k4,thr}`); per-checked rates at k = 1, 2, 4 and Threshold (`c2.pooled.*.perchecked`, `c2.checked.share.*`); per-benchmark Threshold contrast (`t37thr.<b>.*`).
- Section 5 (not mine): its l.39 sentence "the ratios under confidence order in Section 4 were above two" now needs the per-checked ratios (1.3 to 1.4 at k = 1, 4, Threshold) and the L2R and PARD intervals; its l.53 "different machine" caveat is unchanged.

## TODO keys

- `\N{TODO.design.c2.resamples}`: number of resamples of the C2 intervals (4,000 per `numbers_exp1.py:113`; B39). It appears once, in the fragility paragraph.
- Wanted but not used (no key): intervals for `c2.pooled.{k1,k2,k4,thr}.ratio.perchecked`; matched-confidence break rates by `min_conf` bin; `nld.flores.pre.share`; non-repeated-word sensitivity (`t37nr.pooled.k4.*`); NLD-3B co-reveal split (B46).

## Open for the human author

1. Section heading changed from "Damage Spanish More" to "Break More Spanish Words" (E5). Revert if the lead prefers; the label is unchanged.
2. Why the margin is 1 break per 100 words, and why the additive scale was registered. The text states neither.
3. Whether to move the k = 2 contrast and the k = 8 secondary into the main text or Figure 2 (E7, E8).
4. Label of the `c1.*` keys in the registry (registered then descriptive, versus "exploratory").
5. Keep or drop the NLD-3B FLORES+ row of Table 3.
6. The Section 4 probe paragraph and the other-models paragraph are candidates for moving to an appendix if the page budget requires it.
7. A matched-confidence analysis and per-checked intervals need a CPU run over the stored word rows (no GPU).
