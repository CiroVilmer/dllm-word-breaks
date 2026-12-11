# Review R2: multilingual evaluation

Reviewer profile: multilingual NLP and evaluation (tokenization and fertility, MGSM and FLORES, metric validity, Spanish).

The draft exceeds the eight-page content limit (about 14 pages). I review the content; cuts are listed in Section 4.

## 1. Paper Summary

The paper asks whether diffusion LMs damage word forms more in Spanish than in English, and why. On paired MGSM, FLORES+ and IFEval items, Fast-dLLM v2 under confidence-ordered Top-k writes 2.36 against 0.14 malformed words per 100 at k = 1 and 10.57 against 0.61 at k = 4. The difference of rises, +7.75 [+6.50, +9.04], was fixed before the main runs but is exploratory because the lexicon detector is unvalidated. Crossing order (confidence or frontier) with tokens per step puts L2R and PARD near the AR source model. At k = 2, a rule that forbids two pieces of one word in a step lowers Spanish breaks against a placebo. Within-word commit order is offered as a second mechanism (a hypothesis). On MGSM the converted model's Spanish gap exceeds its source's by 10 to 15 points under L2R. NLD-3B shows no detectable gap change between its AR and diffusion modes. An eleven-language run and a Spanish LoRA pilot complete the paper.

## 2. Summary of Strengths

1. It fills a real gap: within-word damage from dLLM decoding outside English, with paired items and the AR source model (same tokenizer) as anchor.
2. The same-word mechanism gets a sound causal test: a placebo, a count-matched control and NO-ADJACENT-PAIR, with co-commit shares as a dose (Table 24, Figure 3).
3. The decomposition into exposure, coverage and break rate per checked word (Section 4) is reusable, and the authors draw its honest consequence: "most of the factor is exposure".
4. The detector is linguistically careful: 22 regional Spanish dictionaries, a foreign-word rule, splices apart from non-words, and an explicit list of Spanish blind spots (Appendix B).
5. The transparency is exemplary: deviations, exploratory labels, sensitivities (Table 15), a number checker.
6. One finding is under-sold. Adaptive planners keep Spanish word form by committing fewer tokens per pass in Spanish (MGSM: Threshold 1.71 against 2.44, PARD 1.76 against 2.25), so Spanish pays in speed (0.69 against 1.00 at batch 16, Table 23). That equity message deserves a paragraph.

## 3. Summary of Weaknesses

**W1. The headline rests on a detector with no validation that behaves differently in the two languages.**
- It checks 88.0% of Spanish multi-token words but 55.5% of English ones. On Qwen2.5-7B text it flags 0.48 against 3.91 per 100 multi-token words, an 8× asymmetry the paper does not explain. Apostrophe splits ("doesn") are one candidate.
- The name rule follows orthographic convention: it skips English title-case headings, months and nationalities, while Spanish headings in sentence case are checked. Headings are where Lee and Choi (2026) found splices.
- The "false-alarm floor" does not transfer between systems. Fast-dLLM v2 English at k = 1 (3.58 per 100 multi-token words) is below Qwen's 3.91.
- The k = 1 claim is extraordinary: 8.4 of 100 Spanish multi-token words malformed at one token per step (3,641 of 43,431, Appendix E), 17 times the AR source. A native speaker could check that in an hour, and the sheets have existed since 11 November.
- "The direction of the fixed-k contrast should survive" is plausible. Its size, the k = 1 excess and every comparison near the floor are not interpretable yet.

Fix:
- Label the existing sheets: precision per language at k = 1, k = 4 and L2R, with two annotators and kappa.
- Estimate recall with synthetic corruptions (spliced pieces, altered inflectional endings).
- Report an automatic taxonomy of flagged forms (diacritic-only, edit distance 1, verb plus enclitic).
- Express rates as the share of outputs with at least one break, comparable with the human-verified 8.08% that Xu and Cai report for Fast-dLLM v2.

**W2. Language is confounded with tokenization, yet the title, abstract and introduction say "Spanish".**
- The factors from k = 1 to k = 4 are equal (ratio 1.05 [0.64, 1.67]), so the registered additive contrast is mostly the k = 1 gap amplified.
- That gap needs no parallelism. Fast-dLLM v2's main evaluation uses threshold 1, which equals the paper's Top-k with k = 1, so the excess sits in the vendor's non-parallel setting. The title is therefore misleading, and calling τ = 0.9 "the default" is inaccurate (it is the speed setting).
- Across models the data do not follow exposure: LLaDA-8B has the highest es/en ratio (9.1, Table 2) but smaller rises than Fast-dLLM v2 (Table 3).

Fix:
- Report rates per multi-token word for all three models.
- Stratify by number of pieces, frequency and whether the boundary is morphemic.
- Add the planned German, French and Russian runs (Table 7).
- Test a morphological hypothesis in the existing traces. Spanish suffixes such as -ada, -ción or -aron are predictable from agreement, so confidence order may commit them before the stem. Out-of-order words break at 28.5 in Spanish against 8.8 in English (Appendix E). If the early piece is the inflectional ending, "order" becomes a claim about Spanish morphology rather than about tokenization.
- Retitle.

**W3. Several cross-language comparisons are not on a common footing.**
- The FLORES+ first-line cut also governs word breaks (Appendix B: "on FLORES+ from the first line only"). Preambles open 15.9% of Spanish L2R outputs against 5.5% of English ones, and 31.2% against 19.6% of k = 4 outputs. The registered pooled contrast (962 of its 1,625 pairs), the registered PARD-minus-L2R test and the Section 4 chrF++ contrast are therefore partly measured on announcements. Rescore them on the translation line.
- Section 7 prints "−16.0 [−17.7, −14.4] chrF++ into Spanish" for NLD-3B, but Table 27 shows 787 of 962 outputs with a label line (first-line chrF++ 13.10 against 48.85 on the extracted text). Do not print it before rescoring.
- chrF++ changes across target languages and directions (−14.80 against −8.31) do not share a scale.
- The token caps penalize the higher-fertility language: Spanish truncation is 7.0% against 3.0% on MGSM. L2R truncates 5.0% of Spanish answers against Qwen's 1.5%, so the 10- to 15-point extra gap partly measures the token budget.
- The extractors are unchecked on "1.200" and "3,5", and the English part of the gap flips with the extractor (+4.0 against −4.0). Rescore with locale-aware normalization, without capped pairs, and audit the disagreements by hand.

**W4. The eleven-language analysis supports less than the introduction states, and it measures no word form.**
- "Eight of the nine" rests on point ratios (0.42 against 0.45 to 0.52) without intervals, with English and Spanish taken from another checkpoint and batch composition, which the paper shows moves outputs.
- Response language is not reported per language. English reasoning on Thai or Bengali prompts would make tokens per pass a property of English.
- Token cost is measured on the questions, not the answers.
- The extractor's "last sentence" rule depends on punctuation (。, ।, none in Thai), and native digits are unchecked.
- Telugu and Swahili are failed cells, and tokens per pass correlate +0.96 with AR accuracy.

Fix: bootstrap paired pass ratios, identify the language of the outputs, and use fertility on the answers. Otherwise move the analysis to the appendix.

**W5. "Causes and Remedies" overclaims.** Only same-word co-commits are tested by intervention, at k = 2 and post hoc. The word rule is right for 86.7% of Spanish candidates, no accuracy gain is detected, and no arm isolating order was run.

## 4. Comments, Suggestions and Typos

- Cut, in this order:
  1. The fine-tuning pilot (off-topic, no lower-τ control).
  2. The eleven-language analysis, down to one paragraph.
  3. The registration narrative, down to Table 8 and one paragraph.
  4. The conversion hypotheses and preamble rescoring of Section 6.
  5. The comparison with Makarov et al.
  6. The detector-floor caveat, stated about six times: keep one.
- Frame the metric with the non-word against real-word distinction (Kukich, 1992). Real-word slips, common in Spanish agreement, are invisible by design.
- Credit Rust et al. (2021), who also define the share of continued words, and add output exposure (23.1% against 3.0%) to Table 2.
- Report the registered item-averaged rate (deviation 14). The ratio of sums is driven by long, capped IFEval outputs.
- Non-autoregressive MT studied parallel generation into German and Romanian (Gu et al., 2018; Ghazvininejad et al., 2019), so restrict "evidence is in English" to dLLMs.
- Confirm that Xu and Cai ran Fast-dLLM v2 with the threshold rule.
- Figure 2a: add intervals at k = 2. Figure 1: show a Fast-dLLM v2 example.
- Name the Spanish variety of each benchmark.
- Typo: "a NLD-3B output" should read "an NLD-3B output" (Appendix B).
- `generated/check_report.md` names individuals in its machine descriptions; scrub them before release.

## 5. Scores

- Soundness: 2.5. To reach 3.5: labelled precision in both languages, FLORES+ rescored on the translation, and the locale and cap checks on the extra gap.
- Excitement: 3. To reach 4: the five-language word-break run with exposure stratification, or the morphological account shown in the traces.
- Overall Assessment: 2.5. To reach 3.5: the soundness items, a reframed title, and the eleven-language section and the pilot moved out of the main text.
- Reproducibility: 4. To reach 5: release the detector, the flagged-word lists, the outputs and the labelled sheets.
- Reviewer Confidence: 4.

## 6. Limitations and Societal Impact

The Limitations section is thorough but misses:
- the token-cap confound tied to fertility;
- the first-line cut applied to word breaks;
- the capitalization asymmetry;
- response-language drift in the eleven languages;
- the cross-model ordering that contradicts exposure.

Users of high-fertility languages getting slower or worse output (Petrov et al., 2023; Ahia et al., 2023) is a societal point the paper's evidence bears on.

## 7. Ethical Concerns

There are no direct harms. The paper discloses AI-drafted plans and AI-launched jobs, but not whether AI assisted the writing. No licences are given (MGSM, FLORES+, IFEval_es, Bactrian-X, which as far as I know is non-commercial, the dictionaries, the models), the translated GSM8K source is unnamed, and nothing is said about releasing outputs or the detector. When labels are collected, describe the annotators.

## 8. Questions for the Authors

1. (Could change my score.) What is the precision per language at k = 1 and k = 4 on the drawn sheets?
2. (Could change my score.) What are the pooled contrast and the Section 4 FLORES+ contrast on the translation line?
3. (Could change my score.) How many Spanish MGSM outputs use dot-thousands separators or decimal commas, and what is the extra gap after normalization and without capped pairs?
4. What share of Spanish flagged forms are diacritic-only or verb plus enclitic?
5. In out-of-order Spanish words, is the first-committed piece the inflectional ending?
6. Why are English false alarms per multi-token word 8× the Spanish ones?
7. What are the response-language rates of NLD-3B per language?
