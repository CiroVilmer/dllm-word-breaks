# ARR review, R3 (evaluation methodology and statistics)

## 1. Paper Summary

The paper studies how the planner of a diffusion LM (which predicted tokens to commit per step) affects Spanish compared with English, on paired MGSM, FLORES+ and IFEval items. Under confidence-ordered Top-k, Fast-dLLM v2 writes 2.36 detector-flagged malformed words per 100 in Spanish against 0.14 in English already at one token per step. k = 4 multiplies both rates by a similar factor, so the additive Spanish-minus-English rise is +7.75 [+6.50, +9.04]; under the deployed threshold rule it is +0.16 [-0.20, +0.49]. A pace-matched rule that never co-commits pieces of one predicted word lowers Spanish breaks by -4.73 against a placebo (k = 2). An observational count links the remaining breaks to out-of-order commits, and left-to-right planners bring breaks near the AR source model. A Spanish MGSM gap of +18.5 points remains with one-token L2R decoding, +10.0 to +15.0 wider than the AR source's depending on the extractor. NLD-3B is compared with its own AR mode in eleven languages, and a Spanish fine-tune pilot is added. Registrations and deviations are documented in unusual detail (Tables 4-5).

## 2. Summary of Strengths

1. **Exceptional transparency.** Dated plans, a full deviation table, and adverse results in the open: the k = 8 sign flip (Table 6), the failed registered PARD-vs-L2R FLORES+ test (+0.47 against a margin of 0.25), the inconclusive fine-tune checks.
2. **Good design where it matters.** Items are paired across languages. The AR anchor receives the same prompt ids. RQ2 has a count-matched control and a pace-matched placebo (1.805 vs 1.810 tokens per pass), with a monotone dose-response in Table 10. The pilot is held out, and Section 4 decomposes the 17.4x ratio into exposure and per-word rate.
3. **Careful intervals.** Paired percentile bootstrap, stratified for pooled contrasts, on ratio-of-sums rates, with n. "Intervals cover item sampling only" is stated, and the Japanese result is flagged as one of ten uncorrected comparisons.
4. **The 2x2 design separates parallelism from order,** and the paper keeps the forced-k probe distinct from the deployed setting.

## 3. Summary of Weaknesses (most serious first)

**W1. The primary instrument is unvalidated, by the paper's own preregistered standard.** Section 3 says "We have not yet compared the detector with human labels". Appendix B: "On 11 November we drew unlabelled sheets of 100 flagged and 50 unflagged words per language ... so recall is not estimated."

The validity risk differs by language:
- Coverage is 88.0% of Spanish against 55.5% of English multi-token words.
- On fluent Qwen2.5-7B text the detector flags 3.91 English against 0.48 Spanish words per 100 multi-token words.
- Per checked word, the k = 4 Spanish/English ratio is only 1.42 (no interval).

Every word-form claim depends on this detector: the title, RQ2, the order hypothesis. Floor comparisons, such as L2R 0.21 against AR 0.17, are uninterpretable without precision. Limitation 1's "The direction of the fixed-k contrast should survive" is a hypothesis. Xu and Cai, the closest prior study, human-verified its counts.

*Fix:* label the existing sheets (hours of work, not GPU days), with precision stratified by condition (k = 1, k = 4, L2R, AR). Estimate recall from a random sample of checked words, oversampling k = 4 outputs. Report precision-corrected rates and the share of outputs with at least one break, which can be compared with Xu and Cai's human-verified per-output rate for Fast-dLLM v2 at sub-block 8.

**W2. The title attributes to parallel decoding an excess that exists without it, and the "larger rise" is a scale artifact.** At k = 1, with no co-commits, Spanish is already 16.9x English. The multipliers are 4.48 and 4.28, ratio 1.05 [0.64, 1.67]. Section 4 concedes: "The larger Spanish rise is therefore what its higher rate at k = 1 gives." With a 17x baseline difference, almost any multiplicative damage yields a larger additive Spanish rise, so the registered contrast does not show a Spanish vulnerability to parallelism.

In the deployed configuration, parallel commits add no detectable breaks: Threshold minus Top-k k = 1 is +0.17 [-0.18, +0.50] in Spanish (Table 9). "Multiplied by a similar factor" rests on an interval from 0.64 to 1.67: not distinguishable is not the same as similar.

*Fix:* retitle around confidence order or the k = 1 excess. Report the language-by-k interaction on the additive and the log scale. Replace "similar factor" with "not distinguishable".

**W3. Machine and implementation confounds, with one red flag.** In Table 3 the confidence rows ran on VM1, and the frontier rows and Qwen2.5-7B on VM2, so every Table 9 "order" step crosses machines. The English Threshold cell is 73.0 against Makarov et al.'s 84.8 at the same window on the same test set: "unexplained (the machine is one candidate)". The English order effect PARD minus Threshold is +10.5 [+5.0, +16.0], against about +1.9 in Makarov et al.

Implementation evidence adds to the concern:
- Between batch sizes 1 and 16, only 4 of 48 Spanish Threshold outputs are identical (Appendix D).
- The decoder checks cover Threshold at batch size one only, not Top-k, the grouping rules, L2R, PARD or Qwen2.5-7B.
- The registered cross-machine replicate was not run (Table 5).

The interaction behind "parallelism costs accuracy only under confidence order" (-8.5 [-16.0, -1.0]) cancels an additive machine shift, but not a machine-by-planner effect, which a depressed Threshold cell would be. Conversely, L2R minus Top-k k = 1 (-2.14 breaks [-2.51, -1.82]) is a real intervention on order. It would support the order hypothesis far better than the observational 60.8%, but it crosses machines.

*Fix:* rerun Top-k k = 1 and Threshold on MGSM (es, en) on VM2, plus a batch-size-one subset, about 800 decodes. Report run-level variation beside the bootstrap intervals, and soften the interaction heading until then.

**W4. The confirmatory status is weaker than the headline wording suggests.**
- The abstract's "(a contrast fixed before the main runs)" omits that the contrast is read as exploratory.
- The 2 November preregistration specified five Holm-corrected tests; one pooled contrast replaced them, and the metric changed on 9-10 November. All subtypes give +13.92.
- The abstract's -4.73 comes from a k = 2 design dated "12 November, after the main results (post hoc)". The registered k = 4 comparisons against NO-ADJACENT-PAIR and the placebo were not run, and Section 5 does not say so.
- Other post hoc choices:
  - The translation-line scorer ("Checked by eye on a few items, with no measured precision") turns a FLORES+ extra gap of +4.05 [+2.67, +5.45] into -0.65 [-1.35, +0.03].
  - Telugu is dropped.
  - The Section 6 plan was written after the PARD gap was known.
- The decision rule ("Yes if its 95% interval lies above zero, and No if its 90% interval lies within a margin of 1") can return both answers, e.g. at +0.5 with SE 0.15. "Yes" ignores the margin, and the margin is unjustified.
- Readers cannot verify the dates of the plans.

*Fix:* add a main-text claims ledger (claim, status, interval, n, machines crossed). Flag the post hoc status in the abstract and in Section 5. Report the k = 4 result (-4.42 [-5.74, -3.15] against RANDOM-PACED) beside k = 2. Release plan timestamps that a third party can verify.

**W5. The extra gap rests on extractors whose disagreement is as large as the effect.** The Qwen reference gap is 3.5 or 8.5 depending on the extractor, and the extractors disagree on 27 of 200 English outputs. The extra gap is +10.0 [+1.5, +18.5] or +15.0 [+6.5, +23.5], and the abstract's "+10.0 to +15.0" is a range, not an interval. Spanish number formats (decimal comma, thousands period) can bias "last number-like string" extraction differently per model. The NLD-3B comparison is also a different estimand: modes of jointly trained weights, not a converted model against its source.

*Fix:* hand-audit the wrongly scored outputs of Qwen2.5-7B and L2R, about 200. Put an interval in the abstract. Run NLD-3B's source AR model for a comparable estimand.

**W6. Absence of evidence is read as evidence.**
- "a first hint that the Spanish accuracy gap is not about broken words" rests on +7.0 [-1.0, +14.5], measured on MGSM, the benchmark with the fewest breaks; IFEval accuracy of the arms is not shown.
- "the level of the autoregressive source model" (+0.05 [-0.03, +0.13]) states no equivalence margin.
- "eight of nine" languages "save a smaller share of passes" has no paired intervals, and Swahili ties English at 0.42.

*Fix:* reword these as "not detected", and add paired intervals against English.

## 4. Comments, Suggestions and Typos

- **What to cut first if room is needed:**
  1. The fine-tune pilot: Section 7 lines 553-595, plus its Introduction and Conclusion clauses. It has one seed and an unfrozen plan, both checks are inconclusive, and a lower tau on the untuned model matches it.
  2. The NLD-3B data census (lines 475-481), to Appendix C.
  3. The Section 7 FLORES+ preamble sentence.
  4. "Relation to earlier work", shortened to one sentence.

  Use the space for the validation, the ledger and the rerun.
- Table 3 mixes bases: MGSM accuracy, pooled breaks, MGSM tokens per pass. Line 318's "1.59 tokens per pass" for Threshold in Spanish disagrees with Table 3's 1.71; state the basis.
- Figure 2a has no k = 2 intervals, yet Table 6 has one for k = 1 to k = 2. Does the k = 2 point pool the same benchmarks?
- Table 2 omits the NLD-3B FLORES+ rise, which the released number checker lists.
- Give intervals for 1.42, 17.8% / 60.8%, and 28.5 vs 4.0.
- Ratio-of-sums rates weight capped outputs (45.8% of the Spanish k = 4 outputs). Add the registered item-averaged rate as a sensitivity.
- Two definitions of tokens per pass are in use; unify them.
- Figure 1: say how the example was selected.
- Positioning is fair, with three gaps: note that Makarov et al. used Holm-corrected McNemar tests; note that the detector resembles Lee and Choi's out-of-vocabulary proxy; cite Fayyaz et al. in Section 7 and present the AR control as what this paper adds.

## 5. Scores

- **Soundness: 2.5.** Precision and recall of the detector per language, plus a within-machine rerun of the confidence-order cells, would make it 3.5.
- **Excitement: 3.** Evidence that the effect generalizes to further languages, or that breaks matter for human-judged quality, would make it 4.
- **Overall Assessment: 2.5.** With W1 to W3 addressed and the title reframed: 3.5.
- **Reproducibility: 3.5.** The specification is exceptional. A release statement and a run-level variance estimate would make it 4.
- **Reviewer Confidence: 4.**

## 6. Limitations and Societal Impact

The Limitations section is candid. It is missing:
- the batch instability and the narrow decoder checks;
- the post hoc scorer heuristic;
- Limitation 1's last sentence worded as a hypothesis;
- a note that accelerated decoders may give speakers of high-fertility languages worse text by default.

## 7. Ethical Concerns

There is no substantive concern. AI involvement in drafting the plans and running the jobs is disclosed; AI assistance in writing and analysis is not. Say who is accountable when "only the AI assistant's predictions predate the results". No licences are stated for the benchmarks, the fine-tune data (translated GSM8K, Bactrian-X), the sampled Nemotron datasets or the models; confirm that releasing the adapters is permitted. There is no release statement for code, detector, outputs or adapters.

## 8. Questions for the Authors (* = the answer could change my score)

1. * What precision do the sheets give per language and per condition?
2. * Does Threshold on English MGSM on VM2, or at batch size one, reproduce 73.0? Why are your tokens per pass 2.44, against Makarov et al.'s 2.85?
3. * What causes the batch-size instability? Was PARD checked against the reference code?
4. * How do the extractors handle Spanish number formats, and what does an audit show?
5. Why was the grouping experiment moved from k = 4 to k = 2?
6. How was the margin of 1 chosen?
