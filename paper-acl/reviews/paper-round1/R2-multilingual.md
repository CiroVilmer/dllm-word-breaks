# Review R2: multilingual NLP and evaluation (paper round 1)

**Length.** The main text runs to page 14 (Limitations to page 15) against an eight-page limit; I review the content and list cuts under Comments.

## 1. Paper Summary

The paper asks whether parallel commits in diffusion LMs damage word form more in Spanish than in English, why, and how much of a dLLM's Spanish–English accuracy gap the planner causes. Fast-dLLM v2 (Qwen2.5 tokenizer: 33.4% of Spanish vs 5.9% of English FLORES+ words are multi-token) is run on MGSM, FLORES+ and IFEval in both languages, and a new detector counts "word breaks" (non-words and splices among multi-token words). Under confidence-ordered Top-k, Spanish breaks 2.36 vs 0.14 words per 100 at k = 1, and the rise to k = 4 is +7.75 [+6.50, +9.04] larger in Spanish, a contrast fixed in advance but labelled exploratory because the detector is unvalidated; under the deployed Threshold rule it is +0.16 [−0.20, +0.49]. A one-per-word grouping rule lowers Spanish breaks against a placebo at k = 2, and frontier decoders (L2R, PARD) bring Spanish near the AR source model. On MGSM, Fast-dLLM v2's Spanish gap is 10 to 15 points wider than Qwen2.5-7B's even at one token per pass, while NLD-3B shows no detectable gap change between its AR and diffusion modes. An eleven-language MGSM study of NLD-3B and a Spanish LoRA pilot close the paper.

## 2. Summary of Strengths

1. A new outcome in a second language: word form under parallel decoding, measured as a difference of rises on paired items with an AR anchor, which cancels any detector bias that is constant across planners.
2. Interventions with real controls (placebo boundary, count-matched random arm, no-adjacent-pair), and a dose-response between the share of co-committed Spanish words (42.6% to 0.3%) and breaks (8.83 to 3.91 per 100 words).
3. The exposure/coverage decomposition (Section 4, Table 16) is exactly what a multilingual reader needs, and it is reported although it shrinks the headline.
4. The authors catch their own evaluation artefacts: FLORES+ preambles differ by language (15.9% vs 5.5% for L2R) and explain the first-line extra gap; IFEval_es is disclosed as non-parallel.
5. Unusual transparency about registrations, deviations, machines and batch dependence.

## 3. Summary of Weaknesses

**W1. The detector's behaviour differs by language, and the paper's own numbers show it.** It checks 87–90% of Spanish multi-token words but 48–56% of English ones (Table 16). On fluent AR text it flags 0.48 Spanish vs 3.91 English words per 100 multi-token words (Appendix B), so English precision on exposed words is much lower, and the English k = 1 rate (3.58) sits at that floor. Section 4 and the Table 4 caption state that the AR rates *are* "the false-alarm level"; only Appendix B adds "if its outputs hold no real word breaks". Spanish-specific blind spots are untested: (a) tilde omissions ("numero", "tambien") may pass the Zipf ≥ 1.5 web-frequency test (a hypothesis); (b) a Spanish break that spells an English word is "foreign", not a break; (c) agreement and tense slips form real words. The direction of the k = 4 contrast is robust: the Spanish rise (+8.21) is about 18 times the English one (+0.46), more than any plausible precision or recall asymmetry. But every comparison near the floor is uninterpretable without labels: L2R vs AR (+0.05), PARD vs AR (+0.25), PARD vs L2R on FLORES+ (+0.47, the one registered result of Section 5), Threshold (+0.16), the 1.05 ratio of factors and the 1.42 per-checked-word ratio. *Remedy:* label the sheets already drawn (two native annotators per language, κ), add an enriched unflagged sample from k = 4 outputs for recall, report precision by subtype and the share of diacritic-only breaks; until then, take the near-floor comparisons out of the abstract.

**W2. Language is not separable from tokenization, yet the title and conclusions speak of Spanish.** By the authors' decomposition, most of the 17.4× per-word ratio is exposure (23.1% vs 3.0% multi-token output words); what remains is 2.2 [1.7, 3.1] per multi-token word and 1.42 (no interval) per checked word. "Per 100 words" is itself a language-dependent unit, since the denominator counts single-token function words. The most informative evidence is buried in Appendix E: from its counts, out-of-order multi-token words break at 28.5 per 100 in Spanish vs 8.8 in English, in-order ones at 4.0 vs 2.5. Limitation 3 says the excess "cannot be put on multi-token words alone"; the converse also holds. The title also blames parallel decoding, whereas the Spanish excess already exists at k = 1 (2.36 vs AR 0.17) and vanishes at the deployed threshold. *Remedy (existing data):* a per-word model of break ∼ language + tokens per word (2, 3, 4+) + character length + log frequency + out-of-order (+ confidence), with item-clustered intervals; report whether a language term survives. *New runs:* the planned German/French/Russian word-form runs are the right design and belong in this paper. Reword the title and conclusions to "Spanish, where words are more often multi-token".

**W3. Cross-language benchmark comparability is weaker than the pooling assumes.** (a) IFEval_es differs in 64 of 541 instruction lists (a count "reported by an agent and not verified by a person"), yet IFEval weighs most in the pooled ratio of sums. Format instructions interact with the skip rules: all-caps responses are skipped as acronyms, and lowercase responses expose names to checking. (b) On FLORES+, "language" is the output language, so the Spanish and English cells differ in direction and source; chrF++ changes (−14.80 vs −8.31) are compared across target languages, where chrF++ is not calibrated. (c) The first-line scorer is language-asymmetric; it is fixed for Fast-dLLM v2, but NLD-3B's −16.0 chrF++ into Spanish and the registered FLORES+ tests remain on it. *Remedy:* pooled contrast on the parallel IFEval subset and without case/format instructions; a neural MT metric (e.g., COMET) as a sensitivity; rescore NLD-3B.

**W4. MGSM extractors are unvalidated in exactly the language-dependent way that matters.** Section 6 rests on 200 MGSM items and two extractors that disagree on 27/200 English Qwen outputs and flip the sign of the English change (+4.0 vs −4.0). Language-specific failure modes are not examined: Spanish thousands separators and decimal commas ("1.200", "3,5"), and for the eleven languages, native or full-width digits (Telugu yields no answer in 109/200 AR outputs). *Remedy:* a blinded human audit of all extractor disagreements plus a stratified sample per language (a few hours), and counts of non-English number formats.

**W5. The eleven-language analysis supports little of what the abstract and introduction take from it.** Output-language fidelity is checked only for Fast-dLLM v2 in Spanish and English; if NLD-3B answers some MGSM languages in English, tokens per pass describe English text. Token cost is measured on the questions, not the outputs. Tokens per pass correlate +0.96 with AR accuracy over nine languages. Pass ratios have no intervals, "eight of nine" is a sign count, and Swahili and Telugu are degenerate. *Remedy:* report fidelity per language and mode, per-item paired pass ratios with intervals, and output-side fertility, or move the section to an appendix.

**W6. Batch effects may correlate with language.** Fast-dLLM v2 Threshold outputs are token-identical across batch sizes for 4/48 Spanish vs 14/48 English items, and NLD-3B's Spanish accuracy moves 2 points between mixed-language and Spanish-only batches. The paper should state whether languages share batches in every compared cell.

## 4. Comments, Suggestions and Typos

- **Cuts to reach eight pages, in priority order:** (1) the fine-tuning pilot and Table 6 (unrelated to the cross-language claims; its checks do not pass and the τ control is missing); (2) the eleven-language section, cut to one paragraph with Figure 4 in the appendix; (3) the registration narrative repeated in Sections 3–6 (keep one paragraph plus Table 8); (4) the three conversion hypotheses in Section 6, cut to three sentences; (5) "Relation to earlier work" in Section 5; (6) one of the two lower blocks of Figure 3/Table 4. Keep and promote the exposure decomposition.
- The abstract carries about fifteen numbers; keep three.
- Figure 4b: the x-axis is question-side token cost; say so or use output fertility.
- State the Spanish variety of each benchmark (IFEval_es is es-ES).
- Missing references: Cotterell et al. (2018) and Mielke et al. (2019) on language vs modelling difficulty; Kukich (1992) on non-word vs real-word errors; Provilkov et al. (2020), BPE-dropout, to vary segmentation within a language; Rei et al. (2020), COMET.
- Related work is fair to Xu and Cai, Lee and Choi, Fayyaz et al. and Rivera et al., as far as the cited passages show.
- Conclusion, practice 2 recommends "a validated word-form check", which the paper does not yet have; say so.

## 5. Scores

- **Soundness: 2.5.** The k = 4 direction is credible, but the language attribution, the near-floor comparisons and Section 6 depend on unvalidated instruments. Labels (W1), the stratified model (W2) and the extractor audit (W4) would raise it to 3.5.
- **Excitement: 3.** A new angle, but the effect lives at forced parallelism and the deployed rule shows none.
- **Overall Assessment: 2.5.** Fixing W1, W2 and W4 and cutting to eight pages would make it 3.5.
- **Reproducibility: 3.** Protocols are detailed, but the PDF states no code, detector or output release, and outputs depend on batch and machine.
- **Reviewer Confidence: 4.**

## 6. Limitations and Societal Impact

The Limitations section is candid but misses: language-dependent normalization (per 100 words); pooling the non-parallel IFEval_es into the headline; uncalibrated chrF++ across target languages; language-specific extractor failures; output-language fidelity in the eleven-language study; generalization from one language to "high-fertility languages". Rewrite item 3 to say that the design confounds language and tokenization in both directions. On impact, the message that speedups measured in English overstate benefits elsewhere is useful and should be stated.

## 7. Ethical Concerns

None serious. The PDF names no licences for MGSM, FLORES+, IFEval, IFEval_es, the translated GSM8K and Bactrian-X fine-tuning data, the Llama-Nemotron sample or the model weights. AI assistance is disclosed for the registration plans and job execution (Appendices A and H) but not for writing the paper. Planned annotation needs annotator details and pay. The released number-check report names team members in machine labels, which would break anonymity if shared with reviewers.

## 8. Questions for the Authors ([*] = could change my score)

1. [*] Are the 11 November sheets labelled? Precision per language and subtype, and κ?
2. [*] Holding tokens per word, length and frequency fixed, is the Spanish break rate per multi-token word still higher?
3. What share of Spanish breaks are diacritic-only, and what are the English false alarms on Qwen outputs (contractions, names)? How many words per language are classed "foreign"?
4. [*] What is the pooled contrast on the IFEval pairs with identical instruction lists?
5. [*] How do the extractors handle "1.200", "3,5", and Bengali, Telugu or full-width digits? How many Telugu "no answer" outputs contain a number?
6. [*] What share of NLD-3B outputs are in the prompt language, per language and mode?
7. Do Spanish and English items share batches in every compared cell?
