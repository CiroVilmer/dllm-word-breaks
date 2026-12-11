# Review R1 (decoding): "Parallel Decoding in Diffusion Language Models Breaks More Words in Spanish than in English: Causes and Remedies"

Reviewer profile: decoding of masked and block diffusion LMs.

The draft exceeds the eight-page limit (about 14 pages of content before the references). I review the content and list cuts in Section 4.

## 1. Paper Summary

The paper compares word-form damage under dLLM planners in Spanish and English on paired MGSM, FLORES+ and IFEval items. The main model is Fast-dLLM v2 7B, with its AR source model Qwen2.5-7B-Instruct as control; NLD-3B and LLaDA-8B add comparisons. An unvalidated detector counts "word breaks" per 100 words. Under confidence-ordered Top-k, Spanish breaks 2.36 words per 100 at k = 1 (English 0.14), and k = 4 raises Spanish by +7.75 more than English; under Threshold the contrast is +0.16. At k = 2, forbidding two pieces of one predicted word per step lowers Spanish breaks by −4.73 against a placebo; within-word commit order is proposed as a second mechanism. Frontier planners (L2R, PARD) bring Spanish to or near the AR level. Most of the Spanish MGSM gap is already present with L2R, which the authors attribute to the AR-to-diffusion conversion. An eleven-language analysis and a LoRA pilot complete the paper.

## 2. Summary of Strengths

1. To my knowledge, the first cross-lingual measurement of word-form damage under dLLM planners, on paired items, with the AR source model as a false-alarm anchor and a careful exposure decomposition (Section 4).
2. Well-designed grouping arms. The placebo and count-matched control run at matched pace (1.81, 1.805 and 1.79 tokens per pass, Table 24). The dose-response from the share of co-committed Spanish words (42.6% → 0.3%) to the break rate (8.83 → 3.91) is the paper's best causal evidence, with controls that prior dependency-aware decoders (DUS, PUNT, DAPD) lack.
3. The MGSM gap decomposition runs within one machine (Qwen2.5-7B, L2R and PARD; Table 11), and NLD-3B adds a fixed-weights comparison.
4. Unusual transparency: deviations, batch-identity counts (Table 22), run-to-run differences and adverse results are all reported.
5. Forward passes are counted inside the loop, and realized tokens per pass are reported instead of nominal k.

## 3. Summary of Weaknesses

**W1. The title blames parallelism; the paper's data point at commit order.** At deployable settings the Spanish excess tracks order, not the number of tokens per step. Pooled Spanish breaks per 100 words are 2.36 for confidence order at one token per step, 2.53 for Threshold (1.59 tokens per pass), 0.42 for PARD, 0.21 for L2R and 0.17 for AR (Table 4). In Table 4 the order steps are −2.14 and −2.11, against parallelism steps of +0.17 and +0.20.

The registered contrast does not change this. With Fast-dLLM v2's 8-position sub-block, the second pass of each sub-block at k = 4 has no choice: it commits the four remaining positions. So "k = 4" mixes a confidence-ordered choice with a forced fill. Also, both rates are multiplied by the same factor (ratio 1.05 [0.64, 1.67]). A larger additive rise in Spanish then follows mechanically from Spanish's higher k = 1 baseline and 5.7× exposure.

Please retitle around confidence-ordered commits and lead with the k = 1 and frontier contrasts, presenting k = 4 as a stress test. Make the per-multi-token-word rate (2.2 [1.7, 3.1] at k = 4) a primary outcome, and report whether k = 4 breaks fall in the chosen pass or the forced one.

**W2. One mechanism is tested by intervention; the other is correlational and partly misdefined.**

(a) ONE-PER-WORD shows a co-commit cause only under forced Top-k. Its weight under deployed decoders is unmeasured. PARD commits contiguous runs from the frontier, so at 1.76 tokens per pass it likely co-commits many same-word pieces, yet it breaks only 0.42 per 100 words. This suggests co-commits hurt mainly when confidence is low or the right context is not fixed. From existing traces, report co-commit shares and per-word break rates under Threshold and PARD, stratified by the pieces' confidence.

(b) "Out of order" (Section 5, Appendix E) is defined inside the word, so it misses the failure Figure 1 actually shows. "con" is committed in pass 5 to the right of the word, leaving "2 positions left for a word of three tokens". Committing "sanc" and "ada" in separate passes could not have produced "sancionada". The caption ("commits 'sanc' and 'ada' in one pass, without seeing each other") tells half the story: the figure shows a slot-budget, or right-anchor, failure.

The counts are also confounded by confidence: a word is committed out of order precisely when its stem is uncertain. Two cheap k = 1 arms would test the hypothesis. A word-serial arm keeps confidence order across words but goes left to right within a predicted word. A no-right-anchor arm forbids committing a word-continuing piece while its left neighbour is masked. A hypothesis worth stating and checking on NLD-3B: Fast-dLLM v2 keeps AR token shift (its Table 2 ablates it), so a piece committed ahead of its left neighbour is predicted from a mask position's hidden state.

**W3. The decoders are not compared on an equal footing.**

- **Machines.** All confidence-order cells ran on machine 1 and all frontier and AR cells on machine 2, so every order effect crosses machines.
- **The English Threshold cell is anomalous.** It scores 73.0, against Makarov et al.'s 84.8 at the same 8-token window, while L2R (83.0) is near their strict left-to-right 87.1. Your English PARD-minus-Threshold step is +10.5 [+5.0, +16.0], against +1.9 in their window-8 row. Yet the planned rerun "does not rerun Threshold", the cell that most needs it.
- **Batch dependence is severe.** Only 4 of 48 Spanish Threshold outputs are identical between batch sizes 1 and 16 (Table 22), and the intervals cover item sampling only.
- **Undocumented implementation.** There is no parity check against official Fast-dLLM v2 generation. The paper does not say how batched rows are padded and advanced through sub-blocks, or whether the sub-block cache approximation differs by planner. Tokens per pass counts only "the passes that committed those tokens", so any block-completion or cache forward is excluded. State whether such forwards exist and report them, because against AR they are real compute.
- **One τ and one window per model.** Xu and Cai already show that Fast-dLLM v2 breaks rise with sub-block size in English.

To fix: rerun the k = 1 and Threshold MGSM cells on machine 2, and add a batch-permutation replicate of two or three cells. Sweep τ (0.5 to 0.95) for Threshold and PARD and the window (4 to 32) in both languages, to give curves of breaks against tokens per pass. Document the implementation and pass accounting in Appendix D.

**W4. The planner findings are less new than presented.** Frontier order beating confidence order at little cost in parallelism is Makarov et al. (2026) and Hou and Kwok (2026); your English half "agrees in sign". Threshold beating static Top-k is ParallelBench, and dependency-aware grouping is DUS, PUNT and DAPD. Missing references: CoDiLA (Hersche et al., 2026), which names "multi-token words" as what independence breaks, and LSP (Li et al., 2026), which snaps a left-to-right prefix to delimiters to avoid "mid-word" commits and is the closest prior remedy. The paper also leaves margin and entropy confidence and remasking samplers untried. What is new is the language-conditional word-form outcome and the placebo-controlled arms. "Causes and Remedies" overclaims while the second cause is a hypothesis.

**W5. The main dependent variable is unvalidated.** The labelling sheets already exist, and labelling 150 words per language takes hours. Show precision and agreement, plus a recall sample stratified by planner, since detector error may grow as outputs degrade. The English false-alarm floor (3.91 per 100 multi-token words on AR text, against 0.48 in Spanish, Appendix B) limits every per-exposure English comparison.

**W6. Thin secondary experiments dilute the paper.** The eleven-language pass ratios carry no intervals, and tokens per pass correlate +0.96 with AR-mode accuracy over nine languages. In the fine-tune pilot, a constant logit scale matches M2's tokens per pass (3.16 against 3.08). NLD-3B's −16 chrF++ on FLORES+ for L2R and PARD remains unexplained, although rescoring needs no GPU.

## 4. Comments, Suggestions and Typos

**Cuts to reach eight pages, in priority order:**

1. Move the fine-tuning pilot to the appendix.
2. Reduce the eleven-language analysis to one paragraph.
3. State the registration narrative once, with Table 8; today it repeats across Sections 3 to 6, the Limitations and Appendix A.
4. Move Section 6's conversion hypotheses and preamble analysis to the appendix.
5. Move the LLaDA-8B and NLD-3B rows of Table 3 to the appendix.

**Other comments:**

- The abstract is number-heavy, and some numbers lack units ("gives 0.21 with L2R").
- "Three practices follow" does not follow: ONE-PER-WORD's accuracy interval does not support "Report a validated word-form check".
- The conclusion cites MGSM-only rates (0.21 and 0.87); elsewhere the paper uses pooled rates (0.42 and 2.53).
- Table 5 formats signs inconsistently. The Table 6 caption cites Table 25 for a cell that Table 5 already shows. Figure 2a lacks k = 2 intervals.
- Give each model's window in Table 2, and use one definition of tokens per pass throughout.
- Note that LLaDA's single 512-token block departs from its semi-autoregressive default.
- The released number-check report names people's machines by first name; anonymize it.

## 5. Scores

- **Soundness: 3.** Numeric claims hold as hedged, but the framing and the order mechanism go further, and the order effects cross machines. For 4: a same-machine rerun of the confidence cells, a batch replicate, detector precision, and a τ sweep.
- **Excitement: 2.5.** The cross-lingual angle is new; the planner findings mostly replicate prior work. For 3.5: an order intervention and breaks-against-speed curves.
- **Overall Assessment: 2.5.** For 3.5: the above, in a focused eight-page story.
- **Reproducibility: 3.** Outputs depend on batch and machine, and the implementation is undocumented. For 4: released code and traces, plus decoder parity checks.
- **Reviewer Confidence: 4.**

## 6. Limitations and Societal Impact

The Limitations section is candid and mostly adequate. It should add that the Threshold and PARD break mechanisms are untested, that decoding is greedy only, that batch-composition variance is missing from every interval, and that English has a false-alarm floor. On societal impact: speakers of high-fertility languages get worse dLLM output and, under adaptive decoders, also pay in speed (Table 21).

## 7. Ethical Concerns

No concerns with the research itself. Missing: an ethics statement, the licences of models and benchmarks, and a statement on releasing code and traces. AI assistance (plans drafted by an assistant, jobs launched by an agent) is disclosed only in Appendices A and H. It belongs in the Responsible NLP checklist too, together with any writing assistance.

## 8. Questions for the Authors

Questions marked [*] could change my score.

1. [*] Do your Top-k and Threshold decoders reproduce official Fast-dLLM v2 generation token for token on some items?
2. [*] Does rerunning Threshold on machine 2 bring English MGSM toward 84.8?
3. [*] Under PARD and Threshold, what share of Spanish multi-token words are co-committed, and how often do they break, by the confidence of the pieces?
4. [*] Can you run a word-serial or no-right-anchor arm at k = 1?
5. Does each batched row advance through sub-blocks independently? Do idle passes and block-completion forwards count?
6. Is the sub-block cache approximate, and the same for every planner? Do Spanish and English items share batches?
7. [*] Have the detector sheets been labelled?
