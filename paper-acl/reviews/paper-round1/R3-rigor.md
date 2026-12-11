# Review R3: experimental rigor and reporting

The draft exceeds the eight-page limit (main text to page 14); I review the content, and Section 4 lists cuts.

## 1. Paper Summary

The paper asks whether parallel decoding in diffusion language models damages word form more in Spanish than in English, and why. The main model is Fast-dLLM v2 7B, with its AR source Qwen2.5-7B-Instruct as control, on MGSM, FLORES+ and IFEval; NLD-3B and LLaDA-8B add secondary comparisons. A dictionary-based detector counts malformed multi-token words ("breaks"). The pre-specified contrast, the rise from k = 1 to k = 4 in Spanish minus that in English, is +7.75 [+6.50, +9.04] per 100 words, though both rates rise by a similar factor and under the adaptive Threshold rule the contrast is +0.16. Post hoc grouping rules at k = 2 show that forbidding two pieces of one word per step lowers Spanish breaks against a placebo, and frontier decoders (L2R, PARD) bring breaks near the AR level. On MGSM the converted model's Spanish–English gap is 10 to 15 points wider than its source's even at one token per pass, while NLD-3B's gap does not change between AR and diffusion modes. An eleven-language study and a LoRA fine-tuning pilot close the paper. Neither the detector nor the answer extractors has human validation.

## 2. Summary of Strengths

1. **Exemplary disclosure of the registration history.** Appendix A lists 19 deviations, Tables 7–8 give each contrast's status, and where plans conflict the authors apply the stricter rule to their own headline. The metric change and its effect (+13.92 on the registered metric) are reported plainly.
2. **A well-executed paired design.** Same items in both languages, pairs resampled together and stratified by benchmark; the difference of rises cancels a constant detector floor; the AR source model gives a false-alarm reference.
3. **Thoughtful controls in Section 5:** a placebo boundary, a count-matched random arm and a word-blind adjacency rule, with co-commit shares per arm (Table 24) giving a dose–response reading. The authors admit two controls are weak doses, not inert.
4. **A robust gap decomposition.** Section 6 uses three cells from one machine (Qwen2.5-7B, L2R, PARD), and the Spanish loss holds under both extractors (−11.0, −14.0).
5. **Absence of evidence mostly handled correctly** (Section 7: intervals that cannot exclude a loss count against "no loss"); the FLORES+ first-line finding is a useful warning to other evaluators.

## 3. Summary of Weaknesses

**W1. The title credits parallelism with what the data credit to commit order.** The Spanish excess exists at one token per step (2.36 vs 0.14, AR model 0.17). k = 4 multiplies both rates by about 4.4 (ratio 1.05 [0.64, 1.67]), so (4.4 − 1) × (2.36 − 0.14) ≈ 7.5 of the +7.75 is the k = 1 gap times a common multiplier. The reason for the additive scale (English at k = 1 sits at the false-alarm floor) is fair, but it means the English arm adds little and the contrast mostly restates the k = 1 gap. Under the deployed Threshold rule the contrast is +0.16 [−0.20, +0.49]. In Table 4 the order steps move Spanish breaks by −2.14 and −2.11 against +0.17 and +0.20 for parallelism, and Section 5 says "the Spanish excess goes with confidence order more than with parallelism". "Causes and Remedies" also overreaches: the k = 2 arms and criterion came after the k = 1–8 results, the order mechanism has no confidence control, and the fine-tune fails both checks. *Fix:* retitle around what is shown (confidence-ordered decoding breaks Spanish words even at one token per step; frontier commits remove most of it), report both scales in the abstract, and scope "Remedies" to "candidate remedies".

**W2. Every headline rests on unchecked instruments, and checking is cheap.** The annotation sheets, drawn on 11 November, were never labelled (Appendix A, item 2) and cannot estimate recall. The detector checks 88.0% of Spanish multi-token words but 55.5% of English ones; false-alarm rates from fluent AR text may not hold at k = 4 (truncation 45.8% vs 30.0%, loops 28.3% vs 16.7%); English at k = 1 (3.58 per 100 multi-token words) is indistinguishable from the AR model (3.91). Switching extractor moves Qwen2.5-7B English accuracy from 79.0 to 89.5 and the extra gap from +15.0 to +10.0. Table 20 shows about 80 disagreements for the Qwen and Fast-dLLM v2 cells: an afternoon of labelling replaces the range with one number. Labelling the sheets would, by the authors' own preregistration, make the headline confirmatory.

**W3. Machines, batch composition and code revision are confounded with conditions, and run variation is barely measured.** Two virtual machines were never compared token by token; batch size changes at least half of outputs (Table 22); batch composition plus code revision flipped 8 of 200 items (−2.0 points). The Table 4 order steps, every arm against plain Top-k, and the conclusion's third practice cross machines. The claim that the interaction "cancels any offset a machine adds" assumes an additive, planner-independent offset, which is not obvious when numerics change token paths. The confidence-order English cell (73.0) is 11.8 points below Makarov et al.'s 84.8 at the same window while the frontier cell is 3.2 below, the pattern a first-machine deficit would produce. "Single seed" means single run: intervals omit run variation of about 2 points, the size of several reported effects (PARD adds +1.5; L2R − PARD +1.0). The released number-check report lists numbers awaiting a rerun; include it, and estimate run variation for the accuracy headline (e.g., reshuffled batches).

**W4. The registration cannot be verified, partly post-dates the data, and ignores multiplicity.** The abstract says the contrast was "fixed before the main runs", but the plans are AI-drafted files in a private repository, four of six headed "draft", and the approved preregistration names no version. The Section 6 plan was written after the PARD gap was known (the † estimates). At the realised standard error (0.653) the rule could not return No, and the pilot power calculation is not reported. Hundreds of intervals are uncorrected, and some featured results sit at the edge (Spanish interaction −8.5 [−16.0, −1.0]). *Fix:* timestamp the plans externally or release the history; report the power calculation; give Holm-adjusted intervals for a small family per research question.

**W5. "No detectable difference" and equivalence are sometimes swapped.** A margin like the 0.25 registered in the L2R/PARD plan would make "L2R reaches the AR level" (+0.05 [−0.03, +0.13]) a formal equivalence. Conversely, the abstract's "does not detectably change" for NLD-3B (−0.5 [−6.0, +5.5]) hides the informative part, that a widening as large as Fast-dLLM v2's is excluded, and "without detectable accuracy change" for ONE-PER-WORD hides an interval reaching +14.5.

**W6. Analyses possible with existing data are missing:** (a) the extra gap without pairs cut at the cap (Spanish truncation 5.0% for L2R vs 1.5% for Qwen, not negligible against an 11-point loss); (b) the out-of-order analysis controlling for commit confidence from the stored traces; (c) intervals for the pass ratios behind "eight of nine languages", whose Spanish and English cells come from a different run (Appendix F); (d) NLD-3B FLORES+ rescored without preambles, without which −16.0 chrF++ cannot be read.

**W7. The paper tries to do too much.** Four research questions, three experiments, four models, eleven languages, a training pilot and 29 tables. The abstract holds more than a dozen numbers but no sentence a reader takes away, and sentences stack three intervals with qualifiers. Section 7 answers a different question with a different model and extractor.

## 4. Comments, Suggestions and Typos

Cuts to reach eight pages, in priority order:
1. All of Section 7, to the appendix or a separate paper; one sentence in the conclusion.
2. Most of the registration narrative of Sections 3–4, to Appendix A; keep three sentences and a short Table 8.
3. The LLaDA-8B and NLD-3B rows of Table 3 and the exposure/coverage breakdown.
4. The FLORES+ preamble paragraph (one sentence remains), "Relation to earlier work" (fold into Section 2) and "Training for parallelism".
5. The out-of-order paragraph, reduced to one hypothesis sentence.

Other:
- A plot of Spanish breaks against co-committed share across the five arms (Table 24) would carry Section 5 better than Figure 3.
- 0.21 means two things: L2R pooled in the abstract, PARD on MGSM only in the conclusion (whose pooled value is 0.42). Use one scope.
- ONE-PER-WORD accuracy: the introduction cites +7.0 [−1.0, +14.5] (same machine), the conclusion +4.5 [−2.5, +11.5] (across machines). Keep the same-machine one.
- Table 6 gives 0.86 for the merged copy, which differs from the evaluated M2 on 77 of 200 outputs; report the evaluated 1.24.
- Section 3 defines tokens per pass three ways; use one, or both as Table 25 does.
- Figure 2: give the k = 2 word-break intervals. Figure 1: state the search rule and why an NLD-3B example opens a Fast-dLLM v2 paper.
- Table 5's standard-extractor columns drop "+" signs; page 5 has a large blank gap; state whether both machines had identical drivers and builds; cite the translated GSM8K data of the fine-tune.
- Related work is fair to the sources I checked (Makarov et al.'s effects are at a 128-token window, as stated; Xu and Cai's 8.08% is a share of outputs). Xu and Cai also show Fast-dLLM v2 rates rising with sub-block size, which supports the window caveat.

## 5. Scores

- Soundness: 3
- Excitement: 3
- Overall Assessment: 2.5
- Reproducibility: 4
- Reviewer Confidence: 4

To raise each by one: **Soundness**, labelled detector precision per language (k = 1, k = 4, L2R), resolved extractor disagreements, the cross-machine rerun and the truncation-free extra gap. **Excitement**, one story (order drives the Spanish excess; conversion costs Spanish reasoning) shown in a second high-fertility language. **Overall**, both, plus the eight-page cut and a title matching the evidence. **Reproducibility**, an anonymised release of code, outputs, traces and sheets.

## 6. Limitations and Societal Impact

The twelve-item section is unusually complete. Missing: the scale dependence of the headline (W1); that one language pair cannot support claims about high-fertility languages in general; that IFEval_es is not parallel yet IFEval weighs most in the pooled ratio; that the registered rule could not return No; and the remedies' speed cost (ONE-PER-WORD 1.81 vs 1.88 tokens per pass). A sentence on fairness fits the topic: speedups reported in English may cost speakers of other languages quality.

## 7. Ethical Concerns

None serious. AI drafting of plans and launching of jobs is disclosed (Appendices A, H); AI help with the writing is not stated, as ACL policy asks. Licences of MGSM, FLORES+, IFEval, IFEval_es, Bactrian-X (non-commercial) and the four models are not given, nor whether code, outputs and sheets will be released. The number-check report names the machines after individual people, which would break anonymity if shipped as supplementary material.

## 8. Questions for the Authors

★ = the answer could change my score.

1. ★ What is the detector's precision per language from the labelled sheets, separately on k = 4 and frontier output?
2. ★ What does hand-labelling the Table 20 disagreements give for the extra gap of L2R?
3. ★ Did the cross-machine rerun give identical tokens? If not, how much do break rate and accuracy move?
4. ★ What is the extra gap without pairs in which either model hits the cap?
5. Is the next-token-tuned Qwen2.5-7B on the conversion data (the Fast-dLLM v2 paper's NTP row) available? One AR run would separate data from objective.
6. Why is your confidence-order English MGSM cell 11.8 points below Makarov et al.'s at the same window?
7. What standard error did the pilot predict, and why was the margin set where the rule could not return No?
