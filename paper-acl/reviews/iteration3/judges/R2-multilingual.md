# Review R2: multilingual NLP and tokenization (ARR form)

Content fits pages 1 to 8. If room is needed, my cuts are under Comments.

## 1. Paper Summary

The paper asks whether the parallel commits of masked diffusion LMs damage Spanish words more than English ones, and why. On the same MGSM, FLORES+ and IFEval items in both languages, Fast-dLLM v2 under confidence-ordered Top-k produces many more dictionary-flagged "word breaks" in Spanish already at k = 1 (2.36 vs 0.14 per 100 words). Going from k = 1 to k = 4 raises Spanish breaks more in absolute terms (+7.75 per 100 words, a contrast fixed in advance and read as exploratory). The authors attribute most of the language difference to exposure: many more Spanish words are multi-token. A grouping rule that keeps the pieces of a predicted word in separate steps lowers Spanish breaks against a placebo. Committing from the frontier (L2R, PARD) brings breaks near the AR source model's level. Words committed out of order are proposed, as a hypothesis, to be a second cause. On MGSM the Spanish gap of Fast-dLLM v2 is already 10 to 15 points wider than Qwen2.5-7B's at one token per pass, while NLD-3B shows no such widening between its AR and diffusion modes. An eleven-language MGSM study and a Spanish LoRA pilot round out the paper.

## 2. Summary of Strengths

1. The design fits the cross-lingual question. Items are parallel, and the paper uses AR anchors that share a tokenizer and weights (Qwen2.5-7B for Fast-dLLM v2, the AR mode of NLD-3B). Fayyaz et al. (2026), the closest multilingual dLLM study, has no AR control.
2. Exposure is quantified with a standard measure (the share of continued words, Rust et al. 2021) for each tokenizer (Table 1). The paper also asks the right first question: is the Spanish excess more than exposure?
3. The grouping-rule experiment has a placebo and a count-matched control, so it is a real intervention, not a correlation. The order account is correctly labelled a hypothesis.
4. The reporting is unusually candid. It uses paired intervals, gives a full list of deviations (Tables 4 and 5), and reports adverse results (the k = 8 sign flip, PARD worse than L2R on FLORES+).
5. It handles multilingual evaluation details that most papers miss: FLORES+ preambles, extractor disagreement, IFEval_es non-parallelism and response-language instructions.
6. The positioning is fair. I checked the passages in the reading logs: Xu and Cai (2026) and Lee and Choi (2026) are English-only and say other languages are untested, and Rivera et al. (2026) is about idioms, not parallel commits.

## 3. Summary of Weaknesses

**W1. The detector's error profile differs by language, and every headline number is a Spanish-minus-English difference of that detector.** In Section 3 and Appendix B, the detector checks 88.0% of Spanish multi-token words but only 55.5% of English ones. On Qwen2.5-7B text it flags 0.48 Spanish against 3.91 English words per 100 multi-token words, eight times as many. Some causes are orthographic, not linguistic:
- English capitalises demonyms, months, languages and title words, so the capitalised-word skip removes more English words.
- Accent errors (cálculo/calculo, más/mas) are invisible, because both forms are words.
- The "foreign" rule hides any Spanish break that happens to form an English string.

The authors' own preregistration makes human validation a precondition (Table 5). What to do:
- Label the sheets already drawn (100 flagged and 50 unflagged words per language), with native speakers, and add a random sample of multi-token words to estimate recall.
- A cheap complement: a synthetic recall test per language. Recombine token pieces of AR outputs at token boundaries, the way the planners do, and measure how many of the corruptions are flagged.
- Also report the share of outputs with at least one break. That number can be set beside Xu and Cai's human-verified rate for Fast-dLLM v2 at block 32 and sub-block 8 (29 of 359 ASSET outputs; English, simplification).

**W2. The English baseline is at the detector's floor, so the abstract's multiplicative reading is not supported.** English at k = 1 has 0.14 breaks per 100 words [0.09, 0.20], below the 0.24 of Qwen2.5-7B that the paper uses as its false-alarm reference. English in-order words break at 2.5 per 100 multi-token words, below Qwen's 3.91 (Appendix E; the scopes differ slightly). The English k = 1 rate therefore cannot be told apart from false alarms. On that basis, "Four tokens per step multiply both rates by a similar factor (4.48 and 4.28)" (abstract, intro, conclusion) and "The larger Spanish rise is therefore what its higher rate at k = 1 gives" (l. 297) overstate. The ratio is 1.05 [0.64, 1.67], which is absence of evidence, not similarity. What to do: reword as "we cannot distinguish the relative rises", or report rates above the AR floor, and plot Figure 2a on a log axis.

**W3. With two languages, Spanish and tokenization exposure stay confounded, and the existing data allow more than the paper does.** Three points:
- (a) Exposure is measured on the k = 4 outputs (23.1% vs 3.0%, l. 306), which are partly the outcome. About 46 of every 100 Spanish multi-token words are flagged at k = 4 (10.57/23.1, my arithmetic), and splices create multi-token strings. Measure exposure on the k = 1, L2R or Qwen outputs of the same items. With Table 1's reference ratio (5.7 instead of 7.7), the per-word excess would be about 3 rather than 2.2.
- (b) The per-multi-token-word comparison sets different populations side by side. Under an English-heavy byte-level BPE, English multi-token words are mostly rare words, loanwords and names. Spanish multi-token words include frequent inflected forms and almost any word with a diacritic. Stratify breaks by number of pieces, Zipf bin, presence of a non-ASCII letter, and whether the token boundary falls on a morpheme boundary (stem|inflection).
- (c) Hunspell dictionaries exist for French, German, Portuguese and Russian. Fast-dLLM v2 at k = 1 and k = 4 on 200 MGSM items in three of these languages would give a fertility gradient within one model and one tokenizer. That is the most direct answer to Limitation 3, and Table 4 shows such a run ("word breaks in five languages") was planned and not done. Without it, "Why Spanish: it has more words that can break" is a decomposition, not an explanation.

**W4. The RQ3 accuracy-gap claim rests on unvalidated extractors and unchecked Spanish number formats.** The extra gap moves from +15.0 to +10.0 with the extractor, and Qwen's English accuracy moves by 10.5 points (79.0 vs 89.5, Tables 7 and 8). Spanish writes "1.200" and "3,5". The harness's last-number regex does not normalise these, so if Fast-dLLM v2 uses Spanish notation more often than Qwen, part of the extra gap is extraction. Output-language fidelity is given only for one cell (97.0%, L2R). What to do: hand-score the 2 × 200 Spanish outputs of Qwen and Fast-dLLM v2 L2R (an afternoon for a native speaker), and report language fidelity for every cell. That would turn "+10.0 to +15.0" into one number.

**W5. The eleven-language analysis (Section 7) uses a predictor that is confounded with how well the model knows each language, and it is measured on the wrong side.**
- Token cost is computed on the MGSM questions, but tokens per pass is a property of the answers. The answer language is not reported, and AR answers are longer in English than in Spanish (298 vs 241 passes, Table 11), so content differs as well as tokenization.
- Bengali, Swahili and Telugu are not among the fifteen multilingual languages of the Nemotron Nano 2 data the paper cites (NVIDIA et al. 2025: Arabic, Danish, German, Spanish, French, Italian, Portuguese, Dutch, Polish, Swedish, Thai, Chinese, Japanese, Korean, Russian). They hold three of the four highest token costs and the three lowest AR accuracies.
- Even over the eight languages the model saw, my Spearman from Table 11 is −0.61 with token cost and +0.63 with AR accuracy (n = 8). The two cannot be separated.
- English and Spanish come from a different evaluation stage than the other nine languages, and "smaller share of passes in eight of nine" rests on differences like 0.42 vs 0.45 with no intervals, next to a −2.0-point run-to-run difference.

What to do: run language ID on the outputs, compute token cost from parallel text (FLORES+) or from the answers, mark seen and unseen languages in Figure 4, add bootstrap intervals for PARD/AR, and remove the "eight of nine" claim from the intro and conclusion unless it survives those intervals.

## 4. Comments, Suggestions and Typos

- **What I would cut first if space were needed:**
  1. The fine-tuning pilot (ll. 553–595 and its conclusion sentence), moved to an appendix. No registered check passes, a lower threshold on the untuned model nearly matches it, and MGSM is in-domain.
  2. "Relation to earlier work" (ll. 426–434), reduced to one sentence.
  3. The FLORES+ −16.0 chrF++ first-line remark (ll. 530–535), which is a format effect.
  4. The registration paragraph (ll. 265–277), compressed to two sentences.
- **An underplayed result.** Under Threshold, Spanish gets 1.71 tokens per pass on MGSM against 2.44 in English (Table 3), and the wall-clock pilot puts Fast-dLLM v2 at 0.69 times Qwen's speed in Spanish against 1.00 in English. That is a speed penalty for Spanish on top of the extra tokens Spanish text already costs, in the sense of Fayyaz et al.'s "double multilingual tax", and multilingual readers would care about it more than the fine-tune. It needs replication (48 items, one run). Forward passes per item per language can already be computed from the existing runs.
- **Inconsistency.** Spanish Threshold tokens per pass is 1.59 at l. 318 and 1.71 at l. 401 and in Table 3. State the scope of each (pooled vs MGSM).
- **Appendix E.** The out-of-order share is the same in both languages (17.8% vs 18.2%, from 1,068/5,882), which deserves a sentence. Spanish in-order words still break at 4.0 per 100, eight times Qwen's Spanish floor, so neither mechanism covers them. Do words committed before their left context explain the rest? Also clarify whether "a piece on its left" means a piece of the same word.
- **Related work.**
  - Scope "Evidence on the damage to word form is English-only" to dLLMs. Iterative NAT with confidence-based re-masking (Mask-Predict, Ghazvininejad et al., 2019) committed BPE pieces in parallel into German and Romanian.
  - For tokenizer–morphology alignment, consider Bostrom and Durrett (2020), Hofmann et al. (2021) and Limisiewicz et al. (2023).
  - State against Fayyaz et al. that your AR-mode control is an advantage, and use their predictor (fertility) for comparability.
- **Conversion data.** Langdetect on a record's first 2,000 characters labels only the dominant language, so Spanish inside English-dominant records is missed. Line-level language ID (e.g. fastText) with a token share would be more informative.
- **IFEval_es** is cited only by a Hub footnote: give authors and licence. Give the source and MT system of the translated GSM8K training problems.
- **FLORES+.** chrF++ scales differ by target language, so read the Spanish-minus-English chrF++ interactions with care. A neural metric would be standard in 2026.
- **Figures and tables.** Figure 3 mixes two reference arms and two machines; the same-machine block alone would read better. Add mean fertility next to the continued-word share in Table 1.
- **Prose.** The prose is very dense, with many inline intervals and hedges. A results table per section would let the text breathe.

## 5. Scores

- **Soundness: 3.** Careful statistics, but the key instrument is unvalidated and behaves differently by language (W1, W2). To raise it by one point: human precision and recall per language, a floor-aware English analysis, and gold-scored Spanish MGSM.
- **Excitement: 3.** A useful, concrete finding for dLLM deployment beyond English, but one language pair and partly expected given exposure. To raise it by one point: two or three more languages showing a fertility gradient (W3c), plus the Spanish speed penalty developed.
- **Overall Assessment: 3 (Findings).** It becomes a main-conference paper with W1 and W3 addressed.
- **Reproducibility: 4.** Settings, versions, caps and seeds are given. Cross-machine non-identity and an unreleased detector or labels (as far as the PDF shows) hold it back.
- **Reviewer Confidence: 4.**

## 6. Limitations and Societal Impact

The Limitations section is thorough and honest. It is missing:
- output-language fidelity and code-switching;
- the seen/unseen pretraining confound in Section 7;
- coverage asymmetries driven by orthography (capitalisation, diacritics);
- the fact that MGSM and FLORES+ Spanish are translations from English (translationese);
- which Spanish varieties the outputs and dictionaries cover.

On societal impact, one sentence is worth adding: speeding up decoding may cost non-English users both quality and speed.

## 7. Ethical Concerns

None serious.
- **AI assistance.** Appendices A and H disclose AI use in drafting the plans and launching jobs. Whether AI assisted the writing is not stated, and ACL policy asks for it.
- **Licences.** No licence is stated for the benchmarks, models, dictionaries or fine-tuning data. To my knowledge Bactrian-X is non-commercial and MGSM and FLORES+ are share-alike, which constrains releasing derived adapters and outputs.
- **Release and annotation.** The PDF states no release intent for the outputs, the detector or the labels. When the labelling happens, describe the annotators (native speakers, variety).

## 8. Questions for the Authors

1. **[score]** What precision do the already-drawn sheets give per language, and what recall does a random multi-token sample give?
2. **[score]** How many Spanish MGSM final answers use "." for thousands or "," for decimals, per model and extractor? What is the extra gap under gold scoring?
3. **[score]** Is the Spanish excess per multi-token word still present when exposure is measured on k = 1 or Qwen outputs and stratified by pieces, frequency and diacritics?
4. Why does Qwen's English false-alarm rate per multi-token word (3.91) exceed the Spanish one (0.48) eightfold? What are those words?
5. Does the Spanish Hunspell setup accept enclitic verb forms (e.g. "calcúlalo", "dándoselo")?
6. What language are the NLD-3B answers in, per MGSM language? Does the token-cost relation hold within the pretraining languages once English is rerun in the same stage?
7. Where do the translated GSM8K training problems come from, and was their quality checked?
