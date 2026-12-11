# Round 1, Section 8 (Conclusion), Limitations and Appendix: Newcomer review

**Summary (five lines)**
1. From the conclusion alone I can write three sentences on what the paper found. I cannot tell from it how far to trust them, which decoder to use, or how large anything is. It contains no numbers and drops the hedges that the body keeps.
2. Three conclusion sentences go beyond the body: "passes a registered test" (Appendix A says the label is exploratory by the paper's own rule), "removes both mechanisms" (PARD still commits pieces of a word together; its Spanish break rate, 0.42 per 100 words, is twice L2R's 0.21), and "the saving shrinks in languages that cost more tokens" (Table 8 shows a ratio of 0.42 to 0.52 everywhere except Bengali).
3. The Limitations name the right risks, but most do not say how much to discount which result. Limitation 7 hides the most useful fact for a reader: under the deployable Threshold rule, almost all of the Spanish excess is already present at one token per step. Limitation 10 misstates the coverage of word form.
4. Several appendix paragraphs cannot be read without the code: the splice definition, the placebo deviation, "loop", "candidate tokens", "a loss" for M2, "two passes" of timing. The "Data size" curve is in fact a curve over training progress of one run, not a set of runs on smaller data.
5. The main text never points to Appendices C, E, F, G or H. Section 7 reads like a second paper, and the caption of Figure 4 contradicts its own panel (b).

---

## 1. The three-sentence test

My attempt, using only Section 8:

> (1) When a diffusion LM commits several tokens per step in order of confidence, it writes more malformed words in Spanish than in English, because more Spanish words are split into several tokens and the decoder commits the pieces of a word together or out of order. (2) A planner that commits only the leftmost masked positions removes that excess while keeping its parallelism, yet Spanish accuracy stays below English. That accuracy gap grew when the AR model was converted to diffusion and did not grow in a jointly trained model. (3) In my own work I should test a decoder in more than one language and report forward passes per word and a word-form measure next to accuracy.

What I could **not** get from the conclusion:
- **How far to trust it.** The detector is unvalidated, and Appendix A says the main contrast's label is exploratory. The conclusion mentions neither.
- **Which model the main finding is about.** The conclusion never names Fast-dLLM v2. "Breaks more words" reads as a general property of dLLMs.
- **The size of anything.** There is not a single number.
- **What to change in my decoder.** The three practices cover evaluation only. The most actionable result of the paper is missing from them: try a frontier planner first when the output language splits many words.
- **What "the remaining gap" means.** Sentences 1 to 4 are about word form. In sentence 5, "the remaining gap" silently becomes an accuracy gap. On a first read I thought PARD left a word-form gap.

## 2. Conclusion, sentence by sentence

| Line | Text | Problem for a newcomer | Rewrite |
|---|---|---|---|
| 631-633 | "the difference passes a registered test on three benchmarks" | (a) The test is pooled over the benchmarks; Table 3 says only that row is a test, but "on three benchmarks" reads as three tests. (b) Appendix A, deviations 1 to 3: the metric was changed after the pilot, the decision label depends on a validation that has not happened ("by our own rule the label of the main contrast is exploratory"), and the registered multiplicity rule was not applied. Finding this in the appendix after reading "passes a registered test" made me distrust the main text. | "With Fast-dLLM v2, the rise in word breaks from one to four tokens per step is 7.75 per 100 words larger in Spanish than in English [+6.50, +9.04], pooled over three benchmarks and positive in each; this is the contrast we registered, and its decision label stays exploratory until the detector is validated (Appendix A)." |
| 634 | "The cause is local." | This is a slogan. "Local" is never defined: local to the word? To the decoder? | Drop it, or write "The damage happens inside single words." |
| 634-636 | "A planner breaks a word when it commits two of its pieces together or commits them out of order" | Section 5 (l.429-433) calls this "a hypothesis that these contrasts support and did not preregister". The conclusion states it as fact. | "Our interventions support, without having been registered, two ways a planner breaks a word: it commits two of its pieces in the same step, or it commits them out of order." |
| 636-637 | "Spanish has five times as many words exposed to that risk" | "Exposed" is undefined here. The ratio matches no number in the paper: 33.4/5.9 = 5.7 in the references, 29.0/4.0 = 7.3 in the outputs. | "...and about six times as many Spanish words as English ones are split into several tokens (33.4% against 5.9%)." |
| 637-639 | "A planner that commits only at the frontier removes both mechanisms" | PARD commits a run of leftmost positions in one pass, so it still commits pieces of a word together. Table 4 shows it: Spanish breaks are 0.42 per 100 words with PARD, twice L2R's 0.21. Table 7 shows the same in every benchmark (MGSM 0.06 vs 0.21, FLORES+ 0.34 vs 0.81, IFEval 0.22 vs 0.38). PARD removes out-of-order commits and reduces co-commits. | "A planner that commits only the leftmost masked positions (PARD) removes the out-of-order commits, and its confidence threshold keeps most co-commits out: Spanish breaks fall from 2.53 to 0.42 per 100 words, and per multi-token word Spanish is no longer worse than English." |
| 639-640 | "...keeps most of the parallelism, so the decoder is not where the remaining gap comes from" | The "so" does not follow: keeping parallelism says nothing about where the accuracy gap comes from. The actual reason is the L2R-versus-PARD control of Section 6. | "L2R, which commits one token per pass, has the same Spanish accuracy as PARD (+0.72 points [−0.87, +2.32]), so parallel commits do not explain the remaining accuracy gap." |
| 641-643 | "The remaining gap sits in the model: converting ... widened its Spanish–English gap, joint training did not" | "Sits" is a metaphor. "Joint training did not" overstates a null result with a ±6-point interval (Table 5: −0.5 [−6.0, +5.5]). Limitation 8 says that this comparison cannot identify the cause. | "Fast-dLLM v2 still solves 20 points fewer Spanish than English MGSM problems, a gap 10.0 to 16.5 points wider than that of its AR source (depending on extractor and planner); in the jointly trained NLD-3B we detect no widening (−0.5 [−6.0, +5.5])." |
| 643-646 | "the saving in forward passes shrinks in languages that cost more tokens, although a small fine-tune recovers part of it" | (a) Section 7 says "Token cost predicts the saving only loosely". In Table 8, PARD needs 0.42 to 0.52 of the AR forward passes in nine of the ten plotted languages; only Bengali stands out (0.70), plus Telugu, which the paper sets aside. Swahili costs 1.60 times English and saves as much as English (0.42). (b) "Recovers part of it": the fine-tune raised tokens per pass in English (+0.72) almost as much as in Spanish (+0.81), and Section 7 says "The gain is not specific to Spanish". If the claim is that the es−en difference narrowed (0.13 to 0.05 tokens per pass), it needs an interval on the difference of the two gains. No other high-cost language was tested. | "Across eleven MGSM languages, NLD-3B with PARD matched its AR mode in accuracy and needed 0.42 to 0.52 of its forward passes in all plotted languages except Bengali (0.70). A LoRA fine-tune on 6.1 million Spanish tokens raised tokens per pass in Spanish and English alike (Spanish 2.27 to 3.08) at unchanged MGSM accuracy (one seed, one task)." |
| 647-653 | Three practices | Practice 1 ("before calling it faster") rests on wall-clock evidence that appears only in an appendix pilot (App. D, ~50 items, one repetition), which the main text never cites. Practice 3 recommends a metric the paper itself has not validated. The decoder recommendation is missing. | See the full rewrite below. |

### Full rewrite of Section 8 (about 250 words; trim the second sentence of paragraph 2 if space is short)

> When Fast-dLLM v2 commits several tokens per step in order of confidence, it writes more malformed words in Spanish than in English: from one to four tokens per step, word breaks rise by 7.75 per 100 words more in Spanish [+6.50, +9.04], in each of three benchmarks, and LLaDA-8B and NLD-3B show the same sign (descriptive). About six times as many Spanish words as English ones are split into several tokens, and our interventions support, as an unregistered hypothesis, two ways a planner breaks such a word: it commits two of its pieces in the same step, or it commits them out of order. A planner that commits only the leftmost masked positions (PARD) removes the out-of-order commits, keeps most co-commits out, and commits about as many tokens per pass as the confidence threshold. It does not close the accuracy gap. L2R and PARD reach the same Spanish accuracy, so parallel commits do not explain the gap, and the gap is 10 to 16.5 points wider than in the AR model that Fast-dLLM v2 was converted from. The jointly trained NLD-3B shows no widening that we can detect. Every word-form number rests on a detector that no human has validated yet.
>
> We draw three practices for work on dLLM decoders. Report forward passes per output word next to the score, in more than one language, because an adaptive rule can turn a quality gap into a cost gap; in our pilot the wall-clock advantage over the AR model disappeared sooner in Spanish (Appendix D). Report word form next to task accuracy: in our runs, removing word breaks did not measurably change accuracy. When the output language splits many words into several tokens, try a frontier planner first.

## 3. Limitations: which result, and how much to discount it

| # | Says which result? | Says how much? | Verdict and rewrite |
|---|---|---|---|
| 1 Metric | "our main contrast". In fact it covers every word-form number: Sections 4 and 5, Tables 3, 4 and 7, Figures 2a and 3a. | No. The paper has the material for it: the AR false-alarm reference (App. B: 0.17 es, 0.24 en), the Zipf sensitivity (+8.12), the placebo (−0.18), and the fact that the contrast compares rises. | "A detector artefact would not explain" (l.662) is too strong: an error that depends on *what* each planner writes could still move with the planner. Rewrite: "No human has labelled the detector's output, so its precision and recall are unknown, and every word-form number in Sections 4 and 5 is conditional on it. Three observations limit the risk without removing it. A false-alarm rate that is the same at k = 1 and k = 4 cancels in the registered contrast, which compares rises; only an error that grows with parallelism, and more in Spanish, inflates it. On fluent AR text the detector flags 0.17 words per 100 in Spanish and 0.24 in English, so it does not over-flag Spanish there. With the language fixed, the rate falls under the word-boundary rules and not under the placebo, which an error that depends only on the language would not produce. A stricter dictionary threshold moves the contrast from +7.75 to +8.12. By the rule we registered, the decision label of the main contrast is exploratory until the validation is done (Appendix A)." |
| 2 Extractors | Only Section 6, but Sections 4 and 5 use the standard extractor alone and Section 7 uses ours alone. | No. "Some outputs" has no count. | Add the count of disagreements if `analysis/` can rebuild it. The planning notes report an exploratory count of 66 of 800 outputs over four cells, from a script outside the repo. Say what the paper's own extractor does: this is described nowhere, neither in Section 3 nor in the appendix. The factsheet gives the rule: last `\boxed{}`, else the last bold number of the last sentence with a number, else the number after the last "=", else the first number of that sentence. Give the range: "the widening of Section 6 is +10.0 to +16.5 points depending on extractor and planner; we read only its sign." |
| 3 Seed | All results. | Partly measurable, and not used. | Greedy decoding on one machine is deterministic (400 of 400 identical outputs on rerun). The run-to-run variation that matters here is numerical: batch size changes 44 of 48 Spanish outputs (App. D). Say that, and that the paper does not know how much scores move with it. |
| 4 GPU / machines | Table 4 cells. | No. | "...Until the confidence-ordered cells are rerun on the frontier machine, read the order effects of Section 5 (+7.25 and +8.50 points) as possibly including a machine difference of unknown size." |
| 5 Small samples | "accuracy differences of a few points". | Vague. | "With 200 items per language, a paired accuracy difference on MGSM has a 95% interval of about ±4 to ±7 points, and a difference of two language gaps about ±6 to ±8.5 (Table 5). The null accuracy results are therefore weak. In particular, 'repairing word form does not repair accuracy' (Section 5) rests on +4.5 points [−2.5, +11.5], which does not exclude a 10-point gain." This also discounts conclusion practice 3. |
| 6 Two languages | Yes. | Fine. | Mention that LLaDA-8B, with another tokenizer, shows the same sign. That is the only evidence the paper has against "it is one tokenizer". |
| 7 Fixed k | Yes. | "Smaller" without numbers. **This is the limitation a newcomer most needs.** | "The registered contrast uses k = 4, where Spanish MGSM accuracy is 12.0%. Under the adaptive Threshold that one would deploy, Spanish breaks 2.53 words per 100 against 0.15 in English, and almost all of that excess is already present at one token per step (2.36 against 0.14). In the realistic setting, then, the Spanish excess comes mostly from confidence order and little from committing several tokens at once (our reading, not tested), and the +7.75 overstates what a deployed decoder does." The title and the first sentence of the conclusion would then need "confidence-ordered" to carry the weight, not "parallel". |
| 8 Two families | Yes. | Fine. | The title "differ in everything" is hyperbole: both are block-diffusion models. Use "Two model families that differ in several ways at once". |
| 9 Fine-tune | Yes. | Partly. | Add that the registered M2-versus-M1 comparison is not reported (see §4, App. A). |
| 10 Spaces | **Misleading.** It implies that word form was measured in the other spaced languages. The paper reports word form only for Spanish and English; for German, French, Russian, Swahili, Bengali and Telugu it also reports only accuracy and forward passes. | — | "Word form in two languages only. We measured word breaks only in Spanish and English; for the other nine MGSM languages we report accuracy and forward passes. Our word definition would not apply to Chinese, Japanese or Thai, which do not separate words with spaces." |

**Missing limitations**
- **Forward passes are not time.** The motivation of the paper is speed. The only dLLM-versus-AR wall-clock comparison is the pilot in App. D (48 to 50 items, one repetition), where Fast-dLLM v2 with Threshold drew level with Qwen2.5-7B at batch 16 in English (1.00) and was slower in Spanish (0.69). A reader who skips the appendix will assume that fewer passes means faster.
- **The grouping rules act on a predicted segmentation.** In Spanish it agrees with the final words for 86.7% of candidate tokens (App. E), so ONE-PER-WORD is an imperfect intervention. Its −4.92 may understate what a perfect boundary would remove (hypothesis).
- **Ordering.** Limitation 7 bears on the headline more than limitations 3 to 6 do. Move it to second place.

## 4. Appendix, paragraph by paragraph

### A. Registration and Deviations

- **"What we registered" (l.1005-1021).** The preregistration vocabulary is never defined: "decision contrast", "margin", "relevance threshold", "declared as tests", "decision labels". I could not tell how a "registered contrast" differs from a "test". Add one sentence before the paragraph: "A registered contrast has its estimand, data and analysis fixed before the runs. A test also has a margin, the smallest effect we would call real, and a decision rule; the other registered contrasts are estimates with intervals."
- **Registered results that the paper never reports.** The fine-tune registrations ("M2 with M1 in tokens per pass", "the English check against M0") have no estimate with an interval anywhere. Table 6 shows 3.08 against 2.74 and an English −2.0 with no interval. Section 7 discusses a different, unregistered control instead (M1 with scaled confidence). Print both registered results with their intervals in Section 7.
- **Deviation 1 (Metric).** The paragraph is clear but gives no reading. Add: "The registered metric gives a larger contrast, so the change did not create the effect." Note also that the deviation hides a finding: at k = 4, 30.41 Spanish and 23.18 English words per 100 are repeats. Repetition is the dominant failure at k = 4, and the main text says only "Repeated words are counted apart".
- **Deviation 2 (Validation).** "With stated bars for precision, recall and agreement": state them. The factsheet gives precision ≥ 0.80, recall ≥ 0.80 and κ ≥ 0.60.
- **Deviation 4 (Placebo, l.1043-1048).** I could not read this without the code. "Predicted segmentation" is defined only in App. E; "sub-block" only in Section 3; "groups the positions before the first shifted start together" has no meaning for a reader. It also contradicts App. E's one-line description ("word starts shifted by one position"). Rewrite, and keep a single description in App. E: "The registered placebo moves every predicted word start (Appendix E) one position to the right. The implemented one does so only inside the current 8-token sub-block, the window from which the planner chooses, and treats the positions before the first moved start as one word." Then say whether the placebo commits as many tokens per step as ONE-PER-WORD. A newcomer needs this to accept it as a control for the boundary rather than for pace.
- **Deviation 5 (Machines).** "The replicate we ran": a replicate of what? Write: "Rerunning the PARD MGSM cells on the frontier machine gave 400 of 400 token-identical outputs. Runs are deterministic on one machine, but this says nothing about identity across machines."
- **Deviation 6 (l.1055).** "The plan named the larger NLD-3B" contradicts itself, since NLD-3B *is* the 3B model. Name the larger model and its size.
- **"Exploratory analyses."** The list is incomplete. It omits the preamble re-scoring (Section 6), the Threshold forward passes per word (Section 4), M1 with scaled confidence (Section 7), the word-rule agreement and the batch-identity check. "(Sections 4 and 7)" reads as both items being in both sections. Flip the rule: "Everything not listed above as registered is exploratory, including ..."

### B. The Word-Break Detector

- **l.1069-1070, "two or more tokens with text and no skip reason".** These are code terms. Rewrite: "The detector checks words made of two or more non-empty tokens. It skips, but keeps in the word count, words next to digits, ..."
- **l.1074-1077, "spelling dictionary", "a word-frequency list", "Zipf frequency".** None is named and Zipf is not explained. Write: "Hunspell dictionaries (22 Spanish regional dictionaries; en_US and en_GB) and the wordfreq list; Zipf is wordfreq's log10 of occurrences per billion words, so 1.5 is about 30 per billion." Cite wordfreq.
- **l.1078-1081, "splice".** "A prefix and a suffix ... that belong to two known words" reads as "both pieces are words" (the *Australianways* reading). The code requires more than that: the suffix must end a different known word that appears in the same output, and no single known word may start and end that way. Without an example I could not tell whether Figure 1's "sancada" is a splice. It is not: *sancionada* explains both ends. Rewrite: "An unknown word is a *splice* when, at some token boundary, its first part (at least 2 characters) begins a known word and its second part (at least 2 characters) ends a different known word that appears in the same output, and no single known word both begins and ends that way. Otherwise it is a *non-word*: 'sancada' (Figure 1) is a non-word, because 'sancionada' explains both ends." Add one real splice from the outputs.
- **l.1082-1087, "duplicate", "loop".** "Loop" clashes with "decoding loop" (Section 3, l.236); call it a *repetition loop*. The paragraph also does not say why it reports loops, or whether loop samples enter the rate. A repeated broken word counts as a duplicate, not as a break, but it stays in the denominator. If so, loops dilute the rate, and more so in Spanish (28.3% of samples against 16.7%), which would make the contrast conservative (hypothesis). State the direction, or report the contrast without loop samples.
- **Sensitivity (l.1088-1090).** There is no reading. Add: "A stricter threshold flags more words as unknown, and the contrast barely moves." The k = 1 → 2 result is not a sensitivity of the detector. It is a dose result, and an important one: 6.01 of the 7.75 already appears at k = 2. It belongs in Section 4 next to Figure 2a.
- **Validation status.** Give the sheet sizes (150 rows per language, 100 flagged and 50 unflagged, plus a 100-row second sheet, if those are the final sheets). Call the AR rate an upper bound on false alarms on fluent text. It says nothing about recall.

### C. Results per Benchmark

- **"LLaDA-8B. The control ..."** "Control" is already used for Qwen2.5-7B (the AR control); call this the *LLaDA check*. "When the schedule goes from one to about four tokens per step": "schedule" is undefined. Write "when the number of steps drops from 512 to 128 on MGSM and from 128 to 32 on FLORES+ (about one and about four tokens per step)". Add the reading: "same direction as Fast-dLLM v2, smaller in size; the intervals of the rises are in Table 3."
- **Translation preambles.** "Preamble" needs an example ("Here is the translation: ..."). "We checked it by reading a sample" is a measured claim without n. Give how many outputs were read and how many were classified correctly, or drop "checked".

### D. Batch Size, Identity and Wall Clock

- **Identity.** This is the most alarming number in the appendix: 44 of 48 Spanish outputs change between batch 1 and 16. The paragraph gives no reading. Did accuracy or the break rate change in that pilot? One sentence with the score difference would tell the reader how much to worry about.
- **Wall clock.** "Wall-clock speed of Fast-dLLM v2 ... relative to Qwen2.5-7B was 2.23" leaves the direction open. Write "Qwen2.5-7B's time divided by Fast-dLLM v2's (above 1: diffusion faster)". "It shrinks sooner in Spanish" rests on one repetition of about 50 items: write "in this pilot it shrank sooner in Spanish".

### E. Grouping Rules and the Word Rule

- **"Does not start a new word".** Explain the tokenizer convention: "in Qwen2.5's tokenizer, a piece that starts a new word carries the leading space".
- **"Candidate tokens", "candidate pairs".** These are undefined. Write "masked positions the planner could commit in that step" and "pairs of such positions".
- **Reading missing.** "One Spanish candidate in eight is assigned to the wrong word, so ONE-PER-WORD enforces the real boundary imperfectly."
- **ONE-PER-WORD.** Add "so a step may commit fewer than k tokens". Without it, RANDOM-PACED makes no sense.
- **SHIFTED-BOUNDARY.** Merge with deviation 4 (see above).

### F. Eleven Languages

- "The word definition of Appendix B does not apply to Chinese, Japanese and Thai" dangles. Table 8 has no word-form column for *any* language. Either say "Table 8 has no word-break column: we measured word form only in Spanish and English" or drop the sentence.
- Add one sentence on a puzzle visible in Table 8: Spanish answers take *fewer* AR passes than English ones (241 against 298), although Spanish questions cost 1.16 times the tokens. The token cost is measured on questions; the passes count answer tokens. A newcomer reading "languages that cost more tokens" assumes the answers cost more.

### G. Fine-Tuning Details

- **Data.** Name the prompt sources and the contamination guard; a reviewer will ask. The code (`training/prompts.py`) aligns GSM8K-es to GSM8K *train*, which makes it disjoint from MGSM (GSM8K test), and screens the Bactrian-X instructions for 8-gram overlap with MGSM and FLORES+. "7,206 of the rest" suggests a subset; write "the remaining 7,603 were split into 7,206 for training and 397 for validation".
- **Training.** "A loss on blocks that are revealed up to a random frontier" cannot be reproduced. "A loss" is unnamed. According to the factsheet it is a self-speculation loss: LK-hybrid on the active set plus cross-entropy, temperature 3, K = 200, η = 0.5. Name it, cite its source, and give its parameters. "Frontier" here means a random cut point in a training block, not the decoding frontier of Section 2: write "a random position f: positions left of f are given, positions right of f are masked". Add the learning rate (5e-5), optimizer (AdamW), warmup, seed and maximum length. Write "α = 64" instead of "scale 64".
- **"Data size" (l.1173-1176). This paragraph misleads.** According to the registry, the four points are checkpoints of *one* run at 25, 50, 75 and 100% of its 676 updates, under a cosine schedule. They are not runs on 1.5, 3.1 and 4.6 million tokens of data. At 25% the model has seen three quarters of one epoch of the full data. Rename it "Training progress" and write "after 25, 50, 75 and 100% of the updates (1.5, 3.1, 4.6 and 6.1 million tokens seen)". Fix Section 7, l.614, the same way: "A quarter of the data" should become "A quarter of the training updates".
- **Wall clock (l.1177-1181).** "Two passes over the same items" collides with the paper's unit, the forward pass; write "two timing runs". Give the number of items and the language. Add why the unmerged adapter is slower despite fewer forward passes: the adapter adds computation to every forward pass.

### H. Compute

- "The evaluation of the first fine-tuning checkpoint" reads as the first saved model checkpoint, step 169. It means the first evaluation round, Table 6. Rename it. The second round, which produced the FLORES+ −0.59 chrF++ of Section 7, is not listed; the factsheet gives 1.74 L4-h for it. Add it, or say why it is excluded.

## 5. Tables and figures in my pages

**Table 7 (per-benchmark scores and word breaks).**
- Readable without the text: mostly. Missing: n per benchmark (200, 962, 491; 463 for IFEval word breaks), which MGSM extractor (standard), the batch size, and intervals.
- Spanish and English are separate columns, so grayscale is not an issue. The render on page 15 leaves a wide gap between the word-break "es" and "en" columns; shorten the header or fix the column width.
- The caption states no reading. Proposed: "Spanish breaks more words than English under every dLLM planner in every benchmark. The frontier planners bring Spanish to within 0.5 per 100 words of the AR model, whose rates (0.05 to 0.38) show the detector's level on fluent text. Intervals for the contrasts are in Tables 3 and 4."
- Add an es − en column, as Table 4 has.

**Table 8 (eleven languages).**
- "Ratio" should read "PARD / AR".
- n = 200 per language is not stated; Figure 4 has it, the table does not.
- Swahili (55% of PARD outputs at the length cap) and Telugu (2.5% accuracy) are not flagged in the table. Add a dagger with a footnote.
- The caption states no reading. Proposed: "Rows are sorted by token cost. The interval of PARD − AR contains zero in every language except Japanese (+6.0), and PARD needs 0.42 to 0.52 of the AR forward passes except in Bengali (0.70) and Telugu."

**Figure 4 (page 9).**
- The caption says "English commits the most and Bengali the fewest". Panel (b) shows Swahili highest (2.52 against English's 2.43). Fix it: "Among languages whose outputs rarely reach the length cap, English commits the most...", or simply correct the ranking.
- Grayscale: in (a), English is hollow and Spanish is filled, but Spanish and the other languages are both filled and differ only in shade. The row labels save it.

## 6. Appendix content I needed in the main text, and orphan appendices

The main text points only to App. A (Section 3), App. B (for repetition only) and App. D (from the Limitations). **Appendices C, E, F, G and H are never referenced.** Figure 4 says "see text" instead of App. F, and Section 7 never points to App. G.

What I missed while reading the main text:
1. **Section 3 / Figure 1:** a definition of splice and non-word with an example (App. B). The Section 3 sentence "either a non-word or a splice of pieces of two words" defines neither term.
2. **Section 4:** the metric change and the label status (App. A, deviations 1 and 2) at the point where the text says "The preregistered contrast" and "The hypothesis survives its test". Also the fact that 6.01 of the 7.75 is already present at k = 2 (App. B), and that repetition reaches 30 words per 100 at k = 4 (App. A).
3. **Section 3 (Word breaks):** that the AR model is the false-alarm reference (App. B). Table 4 carries the Qwen row but no sentence says what it is for.
4. **Section 5:** how ONE-PER-WORD knows a word's boundary before the word exists, and how often it is right (App. E: 86.7% in Spanish).
5. **Section 3 (Decoding), where the batch sizes are listed:** that outputs change with batch size (App. D).
6. **Introduction and Conclusion, wherever "faster" appears:** the wall-clock pilot (App. D).
7. **Section 7:** the data sources, the contamination guard and the nature of the "data size" points (App. G).

## 7. The whole paper as a newcomer

**Where I got lost**
- **Section 4, last paragraph.** "Its rate is an upper bound because the numerator counts every broken word." The detector checks only multi-token words (Section 3, App. B), so every counted break is already a multi-token word. I could not see why the rate per multi-token word is a bound and not exact. Either explain which breaks are not multi-token words, or drop the qualifier.
- **Section 5, "Order against parallelism".** One paragraph holds ten estimates with intervals. "The square" is jargon. None of these effects appears in Table 4, which shows only cell values. Put the four effects and their intervals in Table 4, or in a small figure, and keep two sentences of reading.
- **Section 6.** The same systems have two accuracies: Qwen Spanish 75.5 in Table 4, 81.0 in Table 5. The widening is given as +16.5 (PARD, standard extractor), "+10.0 or +15.0" (L2R) and, in the introduction, "+10.0 to +15.0". I had to rebuild which number goes with which planner and extractor. One small table with the four widenings (2 planners × 2 extractors) would settle it, and the introduction should say "+10.0 to +16.5".
- **Section 7.** It uses three cost units: tokens per pass, passes per answer and token cost of the question. Spanish answers need fewer AR passes than English ones (see App. F above).
- **Vocabulary.** "Planner" (Section 2) and "decoder" are used interchangeably, and the conclusion switches to "decoder". Keep "planner" for the selection rule.

**Which section felt like a different paper:** Section 7. It changes the model, drops word form, and asks a new question: does the saving in forward passes depend on the language? It then adds a fine-tune that helps English as much as Spanish, so it does not remedy the Spanish-English gap that Sections 4 to 6 build. The title promises "Remedies". The remedy for broken words is PARD (Section 5); the fine-tune remedies parallelism in general. Add one bridging sentence at the top of Section 7: "Sections 4 to 6 locate the Spanish gap; here we ask whether the cost side of it generalizes beyond two languages and whether training can lower it." Or retitle the fine-tune as "raising parallelism in a second language". The Section 6 paragraph on translation preambles is a smaller detour of the same kind.

**Most helpful:** Figure 1. The "sancada" example made the failure clear in five seconds. Table 1, the 2 × 2 of planners, is the map I used for the whole paper. Figure 3 is the most convincing evidence figure: the placebo and the pace control sit next to the real rule, and the Spanish/English markers (filled/hollow) survive grayscale.

**Least helpful:** Table 6. Only some columns have both languages ("Passes" and "Time" are Spanish only), the "1" and "–" in the Time column are unexplained, and the M2 − M0 row has no intervals even though the text gives one. The caption's "unchanged accuracy" covers an English −2.0 that has no interval anywhere. In the appendix, Table 7 is a number dump with no intervals, no differences and no reading.

## 8. AI-sounding prose

- "The cause is local." (l.634): slogan. Drop it.
- "The remaining gap sits in the model" (l.641): metaphor. Say what was measured.
- "Two model families that differ in everything" (l.695): hyperbole.
- Elsewhere: "so nothing in the decoder is left to trade" (Section 5, l.472-473) is a slogan; "We report this as a result:" (l.413) is filler.
- The appendix prose is plain and mostly fine. Its problem is terseness, not style.

## 9. Questions I would want answered

1. Do repetition-loop samples enter the word-break rate, and what is the main contrast without them?
2. In the batch-size pilot, how much did accuracy and the break rate change between batch 1 and 16?
3. Does SHIFTED-BOUNDARY commit as many tokens per step as ONE-PER-WORD?
4. What are the registered M2 − M1 tokens-per-pass result and the English M2 − M0 accuracy interval?
5. Which claim does "a small fine-tune recovers part of it" make: a smaller es−en gap in tokens per pass, or something else?
