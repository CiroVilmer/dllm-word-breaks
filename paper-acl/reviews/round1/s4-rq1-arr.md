# Section 4 (RQ1), ARR reviewer report, round 1

**Summary.**
1. The descriptive finding holds up: with Fast-dLLM v2 at an equal number of tokens per step, Spanish gains about 7.75 more flagged words per 100 words than English. It survives the loop, truncation, k = 2 and Zipf checks I ran.
2. The section presents that contrast as a test of the mechanism ("independent commits inside a word"). It cannot be one. Spanish already breaks 2.36 vs 0.14 words per 100 at k = 1. Parallelism multiplies both languages' rates by about the same factor. The registered "No" outcome could not occur at the realized variance.
3. The exposure-versus-fragility paragraph uses the wrong denominator. It counts multi-token words that the detector never checks: 44% of English and 12% of Spanish multi-token words at k = 4. Per checked word, the "2.2× more fragile" becomes about 1.4×, and the ratio is the same at k = 1.
4. The reading "quality under a fixed dose, forward passes under an adaptive rule" does not hold beyond MGSM. Under Threshold, Spanish still loses MGSM accuracy, the pooled tokens per pass are nearly equal, and on IFEval the passes gap narrows.
5. LLaDA and NLD-3B are not replications of the registered contrast: different candidate windows, no k = 1 cell for NLD, and NLD's Spanish FLORES+ outputs are largely English preambles. The section must also say in place that, by its own registration, the label is exploratory.

Scope and evidence status: every number marked "(reviewer)" below is my own computation from the released files. It is exploratory and no human has reviewed it. The other numbers are quoted from the section or from the result files named.

---

## Scores (this section only)

| Criterion | Score | One-line reason |
|---|---|---|
| Soundness | 2.5 / 5 | The headline number is robust, but three of the five paragraphs draw conclusions the design or the arithmetic does not support (mechanism test, fragility ratio, adaptive-rule reading). |
| Contribution relative to related work | 3.0 / 5 | Xu and Cai (2026) already show subword-boundary corruption rising with parallelism, including for Fast-dLLM v2 in English (their §4.7, sub-block sweep 6.13% → 13.65% of outputs; `bib/group1-reading.md`). The new element is a paired Spanish–English comparison with a registered contrast. That is useful but incremental. |
| Experimental design | 3.0 / 5 | Good: paired items, a held-out pilot, an AR false-alarm floor, sensitivity runs. Weak: two languages, a probe at a collapsed operating point (MGSM 12% at k = 4), "replications" whose candidate windows differ, an unvalidated detector. |
| Handling of limitations | 3.0 / 5 | Appendix A and the Limitations are candid. Section 4 itself does not carry the most important caveats: the label is exploratory by registration, the refutation outcome was out of reach, and the stated "upper bound" caveat is wrong. |

---

## What the section claims (as I read it)

1. (L5–8) A registered contrast tests whether independent within-word commits break more words in the language with more multi-token words.
2. (L18–20) The contrast is +7.75 [+6.50, +9.04], so "the hypothesis survives its test".
3. (L55–59) LLaDA and NLD-3B show "the same pattern", and the lower NLD rate is "a first sign that the model matters".
4. (L61–66) MGSM accuracy falls further in Spanish; IFEval does not. The claim is therefore one about word form.
5. (L68–75) Threshold keeps word form near k = 1 levels and "pays in passes instead" (read as a hypothesis in the last sentence).
6. (L77–83) The 17.4× ratio splits into exposure (29.0% vs 4.0% multi-token words) and fragility (2.2× per multi-token word).

---

## Strengths

- Paired Spanish/English items, resampled together, stratified by benchmark. The pilot items are held out.
- The metric change after the pilot is disclosed (Appendix A.1), and the old metric gives a larger contrast (+13.92). So the change did not favour the hypothesis.
- The AR source model gives a false-alarm floor: Qwen2.5-7B has 0.17 (es) and 0.24 (en) per 100 words (Appendix B). This is the right control for detector precision on fluent text.
- L66 ("Our claim about Spanish is therefore a claim about word form") and L75 (the reading labelled a hypothesis) are the kind of restraint ARR reviewers reward.
- The headline is robust to the checks I could run (W6).

---

## Weaknesses, most damaging first

### W1. The registered contrast does not test the stated mechanism, and the text calls it a test that the hypothesis "survives" (L5–8, L20)

The premise (L5) is a mechanism: "If independent commits inside a word are what breaks words…". The registered quantity is an additive difference-in-differences of flagged words per 100 words. Four facts in the paper's own files mean a positive result says little about that mechanism.

1. **The gap exists without any co-commit.** At k = 1 no two pieces are committed together, yet Spanish has 2.36 and English 0.14 breaks per 100 words (L18). Suppose parallelism multiplied whatever breaks words at k = 1 by a common factor m. Then the contrast is (m − 1) × 2.22 ≈ 7.5 for m ≈ 4.4. The observed value is 7.75.
   - Reviewer computation: the k = 4 / k = 1 ratio of pooled rates is 4.48 [3.73, 5.36] in Spanish and 4.28 [2.65, 7.09] in English. The ratio of the two ratios is 1.05 [0.64, 1.69] (items.csv, IFEval exclusion, bootstrap stratified by benchmark, 4,000 resamples, seed 0).
   - Per benchmark: MGSM ×10.8 es vs ×14.4 en; FLORES+ ×5.1 vs ×5.5; IFEval ×4.0 vs ×3.7.
   - On a relative scale there is no Spanish-specific effect of parallelism to report.
2. **The detector can flag only multi-token words.** `broken_words_v2.py`, `classify`: only words with ≥ 2 text pieces and no skip reason are checked. So any damage the detector can see at all shows up mostly in Spanish. That includes generic context degradation and the out-of-order commits that Section 5 blames for the k = 1 floor.
   - The authors' own trace data show that this kind of damage is large. At k = 4, 17.8% of Spanish breaks (4,255 of 23,958) and 21.7% of English breaks (358 of 1,647) fall in words none of whose pieces were revealed together.
   - In that no-co-reveal bin the rate still triples from k = 1 to k = 4: 9.3 → 31.1 per 100 checked multi-token words in Spanish, 7.0 → 21.4 in English (`results/comparison-final/checkpoint-1/plots/data/mechanism.csv`).
   - "Independent commits inside a word" therefore explains part of the rise, not all of it. The registered contrast cannot tell the two apart.
3. **The refutation outcome was out of reach.** L8 says an interval within ±1 "would refute the hypothesis". The registered "No" rule uses the 90% interval (`specs/comparison_experiment/worker/prompt-final.md`, labels for table 37).
   - At the realized SE of 0.653 (`checkpoint-1/RESULT.md`, Table 37), the 90% interval is ±1.07 wide, so it cannot lie inside ±1.
   - The pre-launch power recompute said so: "a 'No' label stays out of reach at the main n" (`checkpoint-1/RESULT.md`, first table).
   - With a variance this large, the test could confirm or be inconclusive, not refute. That is conditional on the variance; under a null in which Spanish behaves like English it would be smaller.
4. **By its own registration the result is exploratory.** The registration made the decision label conditional on detector validation (Appendix A, deviation 2; spec-final Q3a.2 "Precondition"). Section 4 says "preregistered contrast" and "the hypothesis survives its test" and does not mention this.

**Changes requested.**
- Restate the question as descriptive and leave the mechanism to Section 5. Replace L5 with: "We first ask whether, at the same number of tokens per step, more Spanish than English words come out malformed; Section 5 asks why."
- Replace L8 with the registered rule stated exactly: "90% interval inside ±1: No; 95% interval above zero: Yes". Add: "at our sample size the No outcome was out of reach (Appendix A)".
- Replace L20 with: "The contrast meets the registered Yes rule; because the detector has not been validated, our registration makes this label exploratory (Appendix A)."
- Report the relative scale next to the additive one: one sentence with the two k = 4 / k = 1 ratios. Say why the additive scale is the registered one. There is a good reason: the difference-in-differences cancels a constant per-language false-alarm floor, which a ratio does not, and FDv2 English at k = 1 (0.14) sits below the AR floor (0.24).

### W2. The exposure-versus-fragility analysis has a denominator error, mismatched shares and a wrong caveat (L77–83)

1. **Wrong denominator.** The per-multi-token rate divides by `bw_multi`, which counts every multi-token word, including those the detector skips and can never flag: capitalised names not at sentence start, acronyms, words next to digits, LaTeX or markup (`analysis/numbers_exp1.py`, `wb_stats`; `src/dllm_planners/analysis/broken_words_v2.py`, `word_counts`). The skipped share differs by language. At k = 4, only 4,480 of 8,065 English multi-token words are checked (56%), against 46,026 of 52,325 Spanish ones (88%) (mechanism.csv vs items.csv; reviewer).
   - Per **checked** multi-token word, from the same counts (reviewer):

     | Setting | es | en | es/en ratio |
     |---|---|---|---|
     | k = 4 | 52.1 | 36.8 | 1.42 |
     | k = 2 | 33.4 | 19.4 | 1.72 |
     | k = 1 | 9.3 | 7.0 | 1.33 |
     | Threshold | 9.9 | 7.5 | 1.32 |

   - The words at risk are 20.3% of Spanish output words and 1.65% of English ones at k = 4, a 12.3× exposure ratio, not 7×. Exposure × fragility = 12.3 × 1.42 ≈ 17.4, which matches L78.
   - So most of the 17.4× is exposure. The "2.2×" overstates fragility because English has many unflaggable multi-token words (names in MGSM and FLORES+).
2. **The shares come from different outputs than the rates.** "29.0% vs 4.0%" (L79) are shares of k = 1 outputs (registry `c2.share.*`). The k = 4 rates use k = 4 outputs, whose shares are 23.1% and 3.0% (reviewer, items.csv). A reader who multiplies 7.25 × 2.2 gets 16, not 17.4.
3. **The fragility gap is not produced by parallelism.** With the paper's own definition, the es/en ratio per multi-token word is 2.27 [1.63, 3.39] at k = 1 and 2.24 [1.66, 3.11] at k = 4 (reviewer, same script and definition as the registry).
   - The header "More exposed words, and each one more fragile", placed under "Does parallel decoding damage Spanish more?", implies the reverse.
4. **The caveat is wrong.** L82 says the rate is an upper bound "because the numerator counts every broken word". By construction every counted break is a checked multi-token word (`classify`: `scored = len(text_pieces(word)) >= 2 and word.skip is None`; single-token words can only be duplicates, which are excluded). The bias is in the denominator, not the numerator.
5. **Competence confound.** FDv2 is weaker in Spanish (MGSM 61.5 vs 76.5 at k = 1; Section 6 shows the conversion widened the gap). At a fixed k, forced commits therefore land on lower-confidence Spanish positions. A residual 1.3–1.4× per checked word may be a confidence effect rather than anything about Spanish words. The word rows store `min_conf`, so this can be checked.

**Changes requested.**
- Recompute with checked multi-token words as the denominator and report the k = 4 shares with the k = 4 rates. Give the ratio at k = 1, k = 2, k = 4 and Threshold with intervals.
- Delete the "upper bound" sentence or replace it with the denominator caveat.
- Retitle the paragraph, for example "Most of the gap is exposure".
- If you keep a fragility claim, show it at matched confidence (break rate by `min_conf` bin and language).
- The same denominator issue affects the L2R and PARD ratios in Section 5 (0.6, 0.8). Recompute them too.

### W3. "Pays in quality under a fixed dose, in forward passes under an adaptive rule" is not supported beyond MGSM (L68–75)

1. **Threshold also costs Spanish accuracy.** Under Threshold, Spanish MGSM accuracy falls 9.5 points from k = 1 [−16.0, −3.0] (Section 5), against −3.5 in English. Table 4's gap widens from +15.0 to +21.0. The es–en difference of the two drops is −6.0 [−13.5, +1.5] (reviewer, MGSM, 10,000 resamples). So "pays in passes **instead**" (L72) is not what the MGSM numbers show.
2. **Tokens per pass under Threshold** (`checkpoint-1/plots/data/cost_per_cell.csv`):

   | Scope | es | en |
   |---|---|---|
   | Pooled | 1.59 | 1.64 |
   | MGSM | 1.71 | 2.44 |
   | FLORES+ | 1.18 | 1.32 |
   | IFEval | 1.67 | 1.57 |

   On IFEval, Spanish commits more tokens per pass than English.
3. **"The threshold widens it" (L74) is shown for MGSM only.** The es/en ratio of forward passes per word, from k = 1 to Threshold (same file; reviewer arithmetic):

   | Scope | k = 1 | Threshold |
   |---|---|---|
   | MGSM | 1.11 | 1.56 |
   | FLORES+ | 1.38 | 1.57 |
   | IFEval | 1.23 | 1.17 |
   | Pooled | 1.23 | 1.28 |

   The ratio widens on two benchmarks, narrows on IFEval, and barely moves pooled. The section gives the k = 1 baseline for MGSM only.
4. **The dichotomy also fails on the fixed-dose side.** At fixed k = 4, the pooled es/en ratio of passes per word is 1.46 (0.78 vs 0.53), larger than under Threshold (1.28). Spanish k = 4 outputs have more tokens per word (2.61–3.21) than at k = 1.

**Changes requested.**
- Retitle the paragraph, for example "Threshold keeps word form; its cost in passes depends on the benchmark".
- Give the k = 1 baselines for all three benchmarks and the pooled values.
- Add a paired interval for the es–en difference in passes per word (Threshold minus k = 1).
- Drop "instead". Restrict the hypothesis at L75 to what MGSM shows, and add the MGSM accuracy loss under Threshold.

### W4. The two extra models are not replications of the registered contrast (L55–59, Table 3)

1. **Different candidate windows** (`reviews/methods-factsheet.md` §decoding):
   - FDv2 chooses among the 8 positions of a sub-block. At k = 4, the second step of every sub-block commits the 4 remaining positions without choice.
   - NLD-3B chooses within a 32-token block.
   - LLaDA chooses over the whole 512 (MGSM) or 128 (FLORES+) canvas.

   The chance that two pieces of one word are committed together depends on this geometry. So "NLD's Spanish rate is lower than FDv2's 7.24 … a first sign that the model matters" (L59) is confounded by window size. Batch size and tokenizer also differ. I checked that the 200 MGSM items coincide, so that part of "on the same items" is right.
2. **NLD has no k = 1 cell, and its FLORES+ row rests on outputs that are mostly not translations.** In the NLD word rows, about 58% of Spanish FLORES+ outputs at k = 2 and k = 4 open with English preamble wording ("Here's a natural … translation of the sentence:") cut at the newline, against about 16% of English outputs. 27–40% of Spanish outputs have fewer than 5 words. (Reviewer; crude keyword heuristic on `results/nemo-a-flores/metrics/broken_words@2/*.jsonl`, to be verified.) Spanish truncation at the cap is 64–67% vs 11–15% in English (items.csv). The NLD FLORES+ rise of +1.05 is measured on very few Spanish words per item (14–18 vs 23–25).
3. **Unused information.** Table 2 says NLD's Spanish exposure is "not measured", but its output shares are in items.csv: MGSM 22.9–24.0% es vs 7.1% en at k = 2 and 4 (reviewer).
   - LLaDA has more Spanish exposure than FDv2 (49.1% vs 33.4%) yet a smaller rise (FLORES+ +4.59 vs +8.23). Exposure alone does not set the size; the section does not discuss this.
   - LLaDA's MGSM row rests on 50 pairs.
4. **The NLD word rows already allow the decisive analysis** (reviewer, MGSM, checked multi-token words, `co_revealed` field):

   | NLD k = 4 | Co-revealed | Not co-revealed |
   |---|---|---|
   | es | 24.2 per 100 (428 / 1,768) | 4.6 |
   | en | 19.1 per 100 (95 / 498) | 4.4 |

   At k = 2 the co-revealed rates are 10.1 vs 12.8. In this model, per exposed word, Spanish and English are about equally fragile. This supports the exposure mechanism and argues against "each one more fragile".

**Changes requested.**
- Add columns for the candidate window and the realized tokens per pass to Table 3.
- Rename the paragraph "The same sign in two other models, under different block geometries".
- Drop or caveat the NLD FLORES+ row.
- Drop L59 or say that window size is confounded with the model.
- Replace L56's "a quarter of the items" with the counts (50 and 240 pairs).
- Consider replacing the model comparison with the co-reveal breakdown, which is what the mechanism needs.

### W5. Detector bias across languages is the main threat to the headline, and Section 4 does not address it in place

- **Precision.** The AR floor (Qwen2.5-7B: 0.17 es, 0.24 en) shows the false-alarm level on fluent text. It belongs in Section 4, next to L18. It does not cover degraded text.
- **Recall is plausibly asymmetric.** A token-level error in an English (mostly single-token) word often yields a real word or a duplicate, which the detector cannot see. In Spanish it more often yields a non-word.
  - Example from the NLD English k = 4 MGSM output for item 0: "Egg sold sold", "eggs eggs" and "The. remaining" are not counted; "venuevenue" and "peregg" are.
  - Part of the Spanish–English contrast may be visibility rather than damage. This is the reason L66 is right to restrict the claim to word form, but the section title ("Does Parallel Decoding Damage Spanish More?") still promises more.
- **Spanish-specific false alarms.** At the AR floor, enclitic forms ("desglosémoslo") and sentence-initial names ("Kylar", "Kelian") are flagged in Spanish (NLD AR rows, reviewer). They are rare at the floor, but they show that the lexicons differ in coverage.

**Changes requested.**
- Retitle the section ("Does Parallel Decoding Break More Spanish Words?").
- Cite the AR floor at L18.
- Add one sentence saying that asymmetric recall would inflate the contrast.
- As a coarse external anchor, report the share of English outputs with at least one flagged word for FDv2 and compare it with Xu and Cai's Fast-dLLM v2 English rates (6.13–13.65% of outputs on ASSET; different task and detector, so only an order-of-magnitude check).
- If labels stay pending, a recall estimate on a sample with an LLM judge plus spot checks (Xu and Cai's procedure, §2.3) would answer most of this objection.

### W6. The probe sits at a collapsed operating point; the robustness exists but is not shown (L6, L69)

At k = 4 the outputs degrade:
- Loops: 28.2% of Spanish samples, 16.7% of English (Appendix B).
- Samples cut at the length cap: 45.8% vs 30.0% (reviewer, items.csv).
- Output length: 139 vs 167 words per item.
- MGSM accuracy: 12.0%.

A reviewer will ask whether the contrast is an artefact of loops or length. It is not (reviewer, same bootstrap as W1):
- Pairs with no loop sample in any of the four cells: +10.43 [+8.52, +12.52] (998 pairs).
- Pairs with no truncated sample: +7.47 [+6.89, +8.08] (670 pairs).
- Mean of per-item rates instead of a ratio of sums: about +8.2.
- The k = 2 contrast in Appendix B: +6.01 [+5.20, +6.90], with loops at 1.7% / 0.6%.

The subset analyses condition on post-treatment outcomes, so they are sensitivities, not estimates. Most of the Spanish rise already happens by k = 2: 6.30 of the 8.21 rise from k = 1 to k = 4 (2.36 → 8.66 → 10.57 per 100 words).

**Changes requested.**
- Add one sentence with the loop-free and k = 2 results.
- Move k = 2 into the main text: it is the operating point of Section 5 and far less degenerate.
- At L6, say what the probe is: "Top-k fills each 8-token sub-block in 8/k steps; at k = 4 it commits 3.5 tokens per pass in both languages, and the second step of every sub-block takes the remaining four positions."

### W7. The relation between the registration documents and the text should be stated

`specs/comparison_experiment/spec-final/preregistration.md` defines Q3a.2 differently from the paper's description (§Q3a.2, §2.2):
- per model and per benchmark;
- labelled with Holm-adjusted p-values;
- within a family of five that includes LLaDA × {MGSM, FLORES+}.

The single pooled contrast, the CI-based labels and LLaDA's descriptive status come from the checkpoint plan (`specs/comparison_experiment/worker/prompt-final.md`, decision contrast for table 37; the metric fixed 2026-11-10). Appendix A lists multiplicity but not the pooling or LLaDA's demotion. The text says "no test planned" for LLaDA (L56), while the formal preregistration had one. Section 4 also says "preregistered" while Section 3 and Appendix A say "registered".

**Change requested.** Name the document and date that the paper treats as the registration. Add pooling and LLaDA's change of status to the deviations. Use one term throughout.

### W8. The task-accuracy paragraph omits FLORES+ and has a sign problem (L61–66)

- **FLORES+ is missing.** The appendix shows a larger Spanish drop there as well: chrF++ 45.59 → 30.79 (−14.8) vs 52.84 → 44.53 (−8.3). Yet the header says "on MGSM only".
  - If a difference of chrF++ drops across target languages is not interpretable, say so.
  - Otherwise, report it with its paired interval, or a relative drop (es −32%, en −16%).
- **Sign.** "The Spanish drop is larger by −14.5 points" (L63) reads as a negative enlargement. Write instead: "Spanish loses 49.5 points and English 35.0; the difference is −14.5 [−25.0, −3.5]".
- **Floor.** Spanish ends at 12.0%, near the floor, so drops measured on the points scale are hard to compare.

---

## Questions for the author response

1. Which dated document registers the pooled contrast? How does it relate to spec-final Q3a.2 (per benchmark, Holm, LLaDA in the family)?
2. Given that the pre-launch power recompute found "No" out of reach, which outcome of the registered test would have counted against the hypothesis?
3. Is a Spanish-specific effect of parallelism claimed on any scale other than the additive one? What is the ratio of the k = 4 / k = 1 ratios with its interval?
4. What are the per-checked-multi-token-word rates and ratios at k = 1, 2, 4 and Threshold? Do they change with k?
5. Can you put the plot-34 breakdown (breaks by co-revealed pieces) for FDv2 in Section 4, and add a version at matched confidence (`min_conf` bins)?
6. Why is FLORES+ left out of the accuracy contrast?
7. What do NLD's Spanish FLORES+ outputs contain, and does the FLORES+ row of Table 3 survive excluding preamble-only outputs?
8. Why a margin of 1 break per 100 words? What was it calibrated against?
9. Is there any estimate of the detector's recall in English on degraded text?

---

## Figure 2 and Table 3

**Figure 2** (`fig2-dose.png`).
- Grayscale is fine: Spanish is drawn with filled markers and a solid line, English with open markers and a dashed line.
- Panel (a) pools the three benchmarks and panel (b) is MGSM only. That is why the Threshold diamonds sit at different x positions in the two panels (pooled 1.59 vs 1.64; MGSM 1.71 vs 2.44). The caption should say so.
- On a linear axis English looks flat ("stay near zero"), although its rate rises 4.4×. Add a log-scale inset or a per-checked-word panel (see W1, W2), or at least soften "stay near zero" to "stay below 1 per 100 words".
- The caption should state that k = 1, 2, 4 realize about 1.0, 1.9 and 3.5 tokens per pass, so "four tokens per step" (abstract, L7) is nominal.
- Mark panel (b) as exploratory in the caption.

**Table 3.**
- The three blocks use different doses and windows (W4); add the window and the realized tokens per pass.
- Give the pooled pairs as 200 + 962 + 463.
- The caption sentence "Only the first row was registered" needs the qualification in W7.
- I recomputed the six Fast-dLLM v2 rises from items.csv and they match within rounding (FLORES+ en: 0.61 from rounded rates vs 0.62 printed, from unrounded rates).

---

## Minor

- L6: "the same dose of parallelism" is true in tokens per pass (3.53 vs 3.52 at k = 4, `cost_per_cell.csv`), not in words per pass. Say "the same number of tokens per step".
- L19: "outside the margin" is not the registered Yes rule (95% interval above zero). State the rule that was applied.
- L57: give the intervals as "2.78 [2.40, 3.19] per 100 words" in one place instead of after each language.
- L71: "close to the rates at k = 1" has no paired interval. Either add one or say "within the per-cell intervals".
- L83: "Section 5 shows that the extra fragility disappears" inherits the denominator issue of W2.
- Prose: "The hypothesis survives its test." and "It pays in passes instead." are slogan-like and overstate. The rewrites in W1 and W3 replace them.

---

## How the reviewer numbers were obtained (for the authors to reproduce)

- **Inputs.** `results/cp1-main-{mgsm,flores,ifeval}/items.csv`, IFEval response-language exclusion (28 pairs), pairs present in both settings and both languages. Rate = 100 × Σ(bw_non_word + bw_splice) / Σ bw_words. Bootstrap stratified by benchmark, 4,000 resamples, seed 0 (MGSM accuracy contrast: 10,000).
- **Checks.** I reproduced the registered contrast as +7.75 [+6.51, +9.06]. Loops: bw_duplicate / bw_words ≥ 0.15, as in Appendix B.
- **Per-checked-word rates.** From the counts in `results/comparison-final/checkpoint-1/plots/data/mechanism.csv` (words with skip = null), whose break counts equal the items.csv counts.
- **NLD co-reveal split.** Word rows in `results/nemo-a-mgsm/metrics/broken_words@2/*k{2,4}-b32-s0.jsonl`; multi-token, skip = null; break = non_word or splice at τ 1.5, not duplicate.
- **NLD FLORES+ preamble share.** A keyword heuristic on the sample rows' `kept_text` (first 120 characters matching translat|spanish|english|here|sentence|traducci|oraci). Crude: it needs a proper check.
- **Status.** None of these numbers has been reviewed by a human.
