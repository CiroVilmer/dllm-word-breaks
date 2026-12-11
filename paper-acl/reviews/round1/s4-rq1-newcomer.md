# Section 4 (RQ1) — Newcomer review, round 1

**Summary (five lines)**
1. I can state the test and its answer in one sentence after the first two paragraphs. Section 4 does not tell me that, by the paper's own rule, the registered label is exploratory (that is only in Appendix A).
2. The terms "dose", "margin" and "fragility" are used before they are defined, or never defined. "Rise" and "difference of rises" are clear enough, and a formula would make them exact.
3. Three gaps in the argument: why Spanish already breaks 2.36 words per 100 at k = 1, why the test uses the rise rather than the level, and why FLORES+ is missing from the accuracy paragraph whose heading says "MGSM only".
4. The exposure and fragility paragraph is almost followable, but its "upper bound" sentence contradicts the detector definition in Section 3 (every counted break is a multi-token word). Its exposure shares come from k = 1 outputs, while every other number in the paragraph is at k = 4, so the factors do not multiply out.
5. Figure 2 is readable in grayscale, but its caption does not say why k = 4 sits at x ≈ 3.5 or why the Threshold diamonds move between panels. Table 3's caption gives no reading and does not warn that the rows of different models are not comparable in size.

---

## 1. Can I state what was tested and the answer in one sentence?

Mostly yes. From lines 5–20 I can write:

> With Fast-dLLM v2 and Top-k, going from one to four committed tokens per step raises word breaks per 100 words by 8.21 in Spanish and by 0.46 in English. The difference, +7.75 [+6.50, +9.04] over 1,625 item pairs, lies above the registered margin of 1, so the data support the hypothesis that parallel commits break more words in the language with more multi-token words.

Section 4 leaves out three things a reader needs to repeat this sentence honestly:
- Appendix A, deviation 2: "No labels exist yet, so by our own rule the label of the main contrast is exploratory."
- Appendix A, deviation 1: the metric was changed after the pilot. With the registered metric the contrast is +13.92.
- Section 3 says the detector has no human validation.

Section 4 calls the contrast "preregistered" and ends with "The hypothesis survives its test." A reader who skips the appendix leaves with a stronger claim than the paper makes elsewhere. One sentence fixes this (see §6, R1).

## 2. Terms used before they are defined (or never defined)

| Term | First use | Problem | Fix |
|---|---|---|---|
| **dose** (of parallelism) | L6 "the same dose of parallelism"; heading L17; L75 "fixed dose"; figure file `fig2-dose` | A medical metaphor that is defined only through the colon after it. Three related quantities then compete: k (the cap), "tokens committed per forward pass" (the x-axis of Fig. 2, 3.53 at k = 4), and "dose". | Drop "dose". Write "the same number of tokens per step (k)". Heading L17: "At the same k, more Spanish words break." If the word stays, define it once: "dose = tokens committed per step". |
| **margin** | L19 "outside the margin" | L8 describes the margin without naming it. Section 3 L78 says "registered ... its margin" without saying what a margin is. A reader meets the noun first at L19. | L8: "We registered a margin of 1 word break per 100 words: ..." (full rule in §4 below). |
| **rise** | L7 | Clear from L7. In Table 3 "Rise" is a column header; the caption explains it. | Fine. Optionally give the formula once (see §4). |
| **difference of rises** | L19 "The difference between the two rises" | Understandable. Readers with a stats background will look for the name "difference in differences". | Add "(a difference in differences)" once. |
| **pooled over the three benchmarks** | L7 | Does not say whether this means the mean of three numbers or one ratio over all words. The registry and `prompt-final.md` L138 say it is a ratio of sums over all words, so benchmarks with more words weigh more. | "pooled over the three benchmarks (word breaks over all words of the cell)". |
| **exposure** | L79 | Defined in place (the share of multi-token words). | Fine. |
| **fragile / fragility** | heading L77, L83 "extra fragility" | Never defined. The reader has to infer that it means breaks per multi-token word. | "fragility: the share of multi-token words that break". |
| **item pairs** | L19 | Fine. But 1,625 = 200 + 962 + 463, and Section 3 says 491 IFEval pairs. The reader has to subtract the 28 excluded pairs to reconcile them. | Table 3 caption: "IFEval without the 28 pairs that ask for another response language". |
| **forward passes per word** | L73 | Section 3 defines it. It does not say that "word" here means whitespace-separated words (`out_words`, the `\S+` words), while word breaks use letter-run words. The k = 1 value of about 2 passes per English word surprises a reader who thinks in letter-run words. | Add "(tokens include digits and punctuation)" at L74. |

## 3. Paragraph-by-paragraph: question, hypothesis, refutation, result with interval, reading

| Paragraph | Question | Hypothesis | What would refute it | Result with interval | Reading |
|---|---|---|---|---|---|
| Question and test (L4–8) | Yes (heading + L5) | Yes (L5) | Partly. Only the "refute" outcome is stated, with no interval level. It does not say what counts as support or what counts as undecided. | — | — |
| At an equal dose (L17–20) | Inherited | Inherited | Inherited | Yes for the contrast. The four rates (2.36, 10.57, 0.14, 0.61) are given without intervals. | Yes, but "survives its test" leaves out that the label is exploratory (Appendix A). |
| Same pattern in two other models (L55–59) | Implicit ("does it hold beyond one model?") | None (declared descriptive, which is fine) | None | Nemotron rates have intervals. LLaDA appears only in Table 3. Fast-dLLM's 7.24 has no interval and appears in no display of Section 4 (it is in the Appendix C table). The cross-model "lower than" has no interval. | "A first sign that the model matters". The comparison is confounded (see §5). |
| Task accuracy (L61–66) | Implicit | None | None | MGSM and IFEval contrasts with intervals. **FLORES+ is missing.** | Yes, but the heading "MGSM only" goes beyond what was examined (see §5, G). |
| Adaptive rule (L68–75) | Implicit | Stated at the end and labelled hypothesis (good) | None | Word-break rates with intervals. The six passes-per-word numbers have no intervals. | Yes, phrased as a slogan (see §8). |
| Exposure and fragility (L77–83) | Implicit. It should be explicit: "Is the 17-fold gap only because Spanish has more multi-token words?" | Implicit null: exposure alone gives a ratio of 1 per multi-token word | Not stated | Per-multi rates and ratios with intervals. 17.4 is printed without its interval ([13.0, 24.6] exists in the registry). The shares have no interval. | "A gap remains". The upper-bound sentence is wrong (see §6). |

## 4. Sentences I had to read twice, with rewrites

**L5.** "If independent commits inside a word are what breaks words, a decoder that commits several tokens per step should break more words in the language with more multi-token words."
→ "Tokens committed in the same step are predicted without seeing each other (Section 2). If that is what malforms words, committing more tokens per step should malform more words in Spanish, where 33.4% of words span two or more tokens, than in English (5.9%)."

**L6.** "We test this with \topk, which gives both languages the same dose of parallelism: the k most confident masked positions of the current sub-block at every step."
→ "We test it with Top-k, which commits the k most confident masked positions of the current sub-block at every step, so both languages get the same number of tokens per step. In practice both commit 3.5 tokens per forward pass at k = 4 (Figure 2)."
(The realized values are 3.53 and 3.52, `tpf.pooled.k4.*`. They are worth stating: they make "equal" checkable, and they contrast with Threshold, which commits 1.71 tokens per pass in Spanish against 2.44 in English on MGSM.)

**L7.** "The preregistered contrast is the rise in word breaks per 100 words from k = 1 to k = 4 with \fdv, Spanish minus English, pooled over the three benchmarks."
→ give the formula: "Let WB be word breaks per 100 words with Fast-dLLM v2, pooled over the three benchmarks. The registered contrast is Δ = [WB_es(4) − WB_es(1)] − [WB_en(4) − WB_en(1)]."

**L8.** "A contrast whose interval stays within 1 break per 100 words of zero would refute the hypothesis."
The reader cannot tell which interval this is, or what result would count as support. The rule the worker applied (`specs/comparison_experiment/worker/prompt-final.md` L142–146) is: "No" if the **90%** interval lies inside (−1, +1); "Yes" if the **95%** interval lies above zero; "Reverse" if it lies below zero; "Inconclusive" otherwise.
→ "We registered a margin of 1 word break per 100 words. The hypothesis is refuted if the 90% interval of Δ lies inside (−1, +1), supported if the 95% interval lies above zero, and undecided otherwise." (Use the wording that was actually registered.)

**L19.** "... over 1,625 item pairs, outside the margin, and each benchmark shows it on its own (Table 3)."
→ "... over 1,625 item pairs. The whole interval lies above +1, and so does the interval of each benchmark (Table 3)."

**L56.** "\llada ... shows the same sign on a quarter of the MGSM and FLORES+ items"
The reader cannot tell what "same sign" refers to, or why only a quarter of the items was used.
→ "On a seeded quarter of the MGSM and FLORES+ items (50 and 240 pairs; [reason, e.g. batch size 1]), LLaDA's Spanish rise is also larger than its English rise (Table 3; descriptive, no test planned)."

**L59.** "Its Spanish rate is lower than the 7.24 of \fdv on the same items, a first sign that the model matters as well as the planner"
→ "Its Spanish rate is lower than Fast-dLLM v2's 7.24 on the same items (Appendix C). The two decoders differ in more than the model: Nemotron's k = 4 is applied within blocks of 32 tokens, Fast-dLLM v2's within sub-blocks of 8, and the tokenizers differ. We return to the role of the model in Section 6."

**L63.** "The Spanish drop is larger by -14.5 points [-25.0, -3.5]."
"Larger by" a negative number made me stop. On IFEval, "+2.4" then has the opposite meaning.
→ "Spanish loses 49.5 points and English 35.0. The Spanish loss is 14.5 points larger (95% interval 3.5 to 25.0)."

**L64.** "On IFEval the two drops do not differ: +2.4 points [-3.9, +8.8]."
→ "On IFEval Spanish loses 19.2 points and English 21.6. The Spanish loss is 2.4 points smaller, an interval (−8.8 to +3.9 on the same scale) that includes zero."

**L66.** "Our claim about Spanish is therefore a claim about word form; for task scores it holds on MGSM alone."
"Therefore" does not follow from "not preregistered", and "it holds" has no clear subject.
→ "The registered claim is about word form. For task scores we have one exploratory result: Spanish MGSM accuracy falls further than English."

**L70.** "\thr regulates itself, committing only the positions it is confident about."
→ "Threshold commits every position whose confidence exceeds τ = 0.9, so the number of tokens per step follows the model's certainty."

**L74.** "Spanish words have more tokens, so some difference exists even at one token per pass (2.20 against 1.99 on MGSM); the threshold widens it."
→ "At k = 1 each pass commits one token, so passes per word equal tokens per word (digits and punctuation included): 2.20 in Spanish against 1.99 in English on MGSM, a ratio of 1.11. Under Threshold the ratio grows to 1.57, because Threshold commits 1.71 tokens per pass in Spanish and 2.44 in English." The k = 1 baseline should be given for FLORES+ and IFEval too. Otherwise "widens" can only be checked on MGSM.

**L78.** "Per 100 words, Spanish breaks 17.4 times as many words as English at k = 4."
"Spanish breaks words": the decoder breaks them, not the language. The interval is missing.
→ "At k = 4 the Spanish outputs have 17.4 times as many word breaks per 100 words as the English ones [13.0, 24.6]."

## 5. Missing steps in the argument

**A. Why are there breaks at k = 1?** At k = 1 nothing is committed in parallel, yet Spanish breaks 2.36 words per 100. That is 14 times the AR source model's 0.17 (Appendix B). Taken literally, the hypothesis at L5 predicts no such breaks. The reader is left puzzled until Section 5, L32–33 explains them (confidence order can write the end of a word before its start). This is also the reason the test uses the *rise* and not the level, and Section 4 never says so. Add after L7: "Even at k = 1 a confidence-ordered decoder breaks some Spanish words, because it can commit a word's pieces out of order (Section 5), and the detector has a false-alarm floor (0.17 per 100 words for the AR model). Comparing rises removes both, as long as neither changes with k."

**B. Where the rise happens.** Figure 2a shows that most of the Spanish rise happens between k = 1 and k = 2 (2.4 → 8.6, then 10.6 at k = 4). Appendix B gives +6.01 for k = 1 → 2. This is the most visible feature of the figure, and the text never mentions it. One sentence would help, and it would also motivate the use of k = 2 in Section 5.

**C. The contrast mixes exposure and fragility.** L19 reports one number, and the reader does not learn until L77 that it combines "more multi-token words" with "each multi-token word breaks more often". Add at L20: "The contrast does not tell these apart; the last paragraph of this section does."

**D. LLaDA cuts against a pure exposure story.** Table 1 says LLaDA splits 49.1% of Spanish words, more than Fast-dLLM v2's 33.4%. Yet its rises are smaller (+2.08 vs +6.57 on MGSM, +4.59 vs +8.23 on FLORES+). A reader will notice this. The likely reason is the decoder (a global schedule of about four tokens per step, with no blocks), but the text should say why the sizes cannot be compared. Otherwise "the same pattern" invites the objection.

**E. Nemotron vs Fast-dLLM v2 (L59).** Block structure (32 vs sub-blocks of 8), batch size (32 vs 16), tokenizer and extractor all differ. "A first sign that the model matters" is hedged, but the confounds should be named (rewrite in §4).

**F. Are Spanish multi-token words longer in pieces?** If Spanish multi-token words have more pieces on average (three or more) than English ones, part of the 2.2× "fragility" would be exposure at a finer grain. I could not answer this from the paper. Report the mean number of pieces per multi-token word per language, or the per-multi rate split by number of pieces. If the files cannot answer it, list it as an open question.

**G. FLORES+ is missing from the accuracy paragraph.** The heading says "Task accuracy falls further in Spanish on MGSM only". The Appendix C table shows that FLORES+ chrF++ falls by 14.80 in Spanish (45.59 → 30.79) and by 8.31 in English (52.84 → 44.53), a point difference of 6.5 chrF++. The registry computes C1 only for MGSM and IFEval (`numbers_exp1.py`, `register_c1`). Either report the FLORES+ contrast with an interval, or say why it is left out. In its current form the heading reads as if FLORES+ had been checked and showed no difference.

**H. Clash with Section 5.** Section 5, L75 says: "On accuracy we cannot say that Spanish loses more to parallelism." Section 4 says it does on MGSM (k = 1 → 4). Both can be true, because they compare different amounts of parallelism (k = 4 vs Threshold). A newcomer reading both will see a contradiction. Qualify one of them: Section 4 "at k = 4"; Section 5 "at the parallelism of Threshold".

**I. Registration caveat.** See §1. Add after L20: "By our registered rule this label is exploratory until the detector is validated, and the metric was changed after the pilot (Appendix A)."

## 6. The exposure and fragility paragraph (L77–83)

**Is it followable?** The idea is followable: count the breaks per multi-token word instead of per word to remove exposure. Two things stop a careful reader.

**(i) The numbers do not multiply out.** Total factor = exposure factor × fragility factor. The text gives 29.0% vs 4.0% (factor 7.25) and 2.2, and 7.25 × 2.24 = 16.3, not 17.4. The registry source for `c2.share.*` (`numbers_exp1.py` L901–911) shows why: the shares are computed on **k = 1** outputs, while the 17.4 and the per-multi rates are at **k = 4**. The paper's own numbers imply k = 4 shares of 10.57 / 45.79 ≈ 23.1% in Spanish and 0.61 / 20.42 ≈ 3.0% in English (factor ≈ 7.7, and 7.7 × 2.24 ≈ 17.3). This is my arithmetic on printed values; the authors should compute the exact shares. Report the k = 4 shares, or say "at k = 1".

**(ii) The "upper bound" sentence (L82) contradicts the definition.** L82 says: "its rate is an upper bound because the numerator counts every broken word." Section 3, L64 says a word break is "a word made of two or more tokens" that fails the checks, and Appendix B says "The detector checks the words that have two or more tokens." So every counted break is a multi-token word, and the numerator is a subset of the denominator. A newcomer reads the two sentences side by side and cannot reconcile them.

I checked the code to make sure I was not misreading:
- `src/dllm_planners/metrics/broken_words_v2.py` L639–645 assigns `non_word` / `splice` only when `len(text_pieces(word)) >= 2`.
- L720–722 of the same file sets `multi_token` from the same `text_pieces` count.

The numerator (non_word + splice) is therefore contained in `bw_multi`. The note seems to come from `analysis/numbers_exp1.py` L856. It looks inherited from the old metric, where duplicates (which can be single-token words) counted as broken.

If anything, the denominator includes multi-token words the detector skips (capitalized names, acronyms, words next to digits). That makes the per-multi rate a slight *under*estimate of the break rate among the words actually checked. This should go to the evidence checker. For the reader, either drop the clause or replace it with the correct caveat.

**Suggested rewrite of the whole paragraph:**

> **Is the gap only exposure?** At k = 4 the Spanish outputs have 17.4 times as many word breaks per 100 words as the English ones [13.0, 24.6]. Two things can produce that factor. Spanish outputs have more words that span two or more tokens (exposure): X% of Spanish output words at k = 4 against Y% of English ones. And each such word may also break more often (fragility). Dividing the breaks by the multi-token words instead of all words removes exposure. Because the detector only checks multi-token words, this is the share of multi-token words that break. At k = 4 it is 45.79 per 100 in Spanish [41.77, 49.71] and 20.42 in English [14.82, 27.30], a ratio of 2.2 [1.7, 3.1]; under Threshold the ratio is 2.4 [1.6, 3.5]. Exposure therefore accounts for a factor of about 7.7 and fragility for about 2.2 of the total. Under exposure alone the second ratio would be 1. This analysis was not registered. Section 5 shows that under frontier decoding the ratio is compatible with 1.

Two smaller points:
- "Disappears" (L83) is strong when the frontier intervals are [0.3, 1.1] and [0.5, 1.3]. "Is compatible with 1" says what was measured.
- One in five English multi-token words breaks at k = 4 (20.42 per 100). That is worth one clause: English words are not immune; English simply has few multi-token words.

## 7. Figure 2 and Table 3 without the text

### Figure 2 (`fig2-dose.png`)

- **Axes.** Labelled with units: "Word breaks per 100 words", "MGSM accuracy (%)", "Tokens committed per forward pass". Good.
- **Legend.** Direct labels ("Spanish", "English", "Threshold") instead of a legend box. This works for the lines.
  - In (a) the "Threshold" label sits between the two diamonds, so it is unclear which diamond it names (it names both, but the reader cannot tell).
  - In (b) only the English diamond is labelled. The Spanish diamond (x ≈ 1.7, 52%) sits next to the Spanish k = 2 point (x ≈ 1.9, 46%) with overlapping bars and is easy to miss.
  - Fix: label both diamonds, or add a small legend: "● Top-k (k = 1, 2, 4), ◆ Threshold (τ = 0.9)".
- **k labels.** Present in (a), next to the Spanish points only; absent in (b). Add them to (b), or state in the caption that the x positions are the same in both panels.
- **Why is k = 4 at x ≈ 3.5 and k = 2 at x ≈ 1.9?** The values are 3.53 / 3.52 and 1.87. A newcomer expects 4 and 2. The caption should say that x is the *measured* rate (tokens before end-of-text divided by the passes that committed them) and why it falls below k. The authors know the reason; I could not find it in the text.
- **The Threshold diamonds move between panels.** English Threshold is at x ≈ 1.64 in (a) and x ≈ 2.44 in (b). The same decoder appears to change speed, because (a) pools three benchmarks and (b) is MGSM only. Caption: "x is measured on the items of each panel."
- **Grayscale.** Spanish is a solid line with filled markers, English a dashed line with hollow markers, and the blue is much darker than the orange. The two languages are easy to tell apart in grayscale. Good.
- **Intervals.** The English bars in (a) are smaller than the markers. Say so, so readers do not assume they are missing.
- **Does the caption state the reading?** For each panel, yes ("rise ... stay near zero", "falls further in Spanish"). It does not say that the result in (b) is exploratory. It also leaves out the two readings the text relies on later:
  - Threshold sits at the k = 1 word-break level while committing about 1.6 tokens per pass.
  - In (b) Threshold commits 2.4 tokens per pass in English but 1.7 in Spanish.

Suggested caption:

> **Figure 2:** Fast-dLLM v2 with confidence-ordered planners. Spanish: solid line, filled markers; English: dashed line, hollow markers. x: tokens committed per forward pass, measured on the items of each panel (below k because [reason]). Circles: Top-k with k = 1, 2, 4; diamonds: Threshold (τ = 0.9). (a) Word breaks per 100 words, pooled over MGSM, FLORES+ and IFEval: the Spanish rate rises from 2.4 to 10.6, most of it by k = 2, while the English rate stays below 1; Threshold commits about 1.6 tokens per pass at the k = 1 rate. (b) MGSM accuracy, standard extractor: both languages fall with k, Spanish further (exploratory); Threshold commits 2.4 tokens per pass in English but 1.7 in Spanish. Bars: 95% paired bootstrap intervals over items; in (a) the English bars are smaller than the markers.

### Table 3 (page 5)

- **Units.** In the caption ("word breaks per 100 words"). Acceptable. A header "Rise (per 100 words)" would make the table stand alone.
- **Header.** "Spanish minus / English" does not say of what. → "Difference (es − en)".
- **Row label.** "All three (registered)" → "Pooled, 3 benchmarks (registered)".
- **Comparability.** The three blocks use different manipulations: k = 1 → 4 within sub-blocks of 8; LLaDA's "about one → four tokens per step" over the whole answer; Nemotron's k = 2 → 4 within blocks of 32. Nothing in the table or caption warns that the sizes cannot be compared across models. Combined with the LLaDA fertility of 49.1% (Table 1), a reader will draw the wrong conclusion from the smaller LLaDA and Nemotron numbers.
- **n.** The IFEval count of 463 against Section 3's 491 is unexplained in the table. The LLaDA counts of 50 / 240 are explained only in the text.
- **Reading.** The caption does not state it. Add: "Spanish rises more in every row; no interval includes zero."
- **Registered status.** "Only the first row was registered as a test." Add "its label stays exploratory until the detector is validated (Appendix A)."
- **Grayscale.** No color. Fine. The intervals are in a very small font but legible in `page-05.png`.

Suggested caption:

> **Table 3:** Rise in word breaks per 100 words when a confidence-ordered planner commits more tokens per step, in Spanish (es) and English (en), and the difference of the two rises (es − en) with its 95% paired bootstrap interval. Spanish rises more in every row and no interval includes zero. Only the first row was registered; its label stays exploratory until the detector is validated (Appendix A). The other rows are descriptive. The models use different step changes (Top-k within sub-blocks of 8; LLaDA's step schedule over the whole answer; Nemotron within blocks of 32), so sizes are not comparable across models. IFEval leaves out 28 pairs that ask for another response language; LLaDA ran on a seeded quarter of the items.

## 8. AI-sounding prose

The prose is terse, with no filler. The problems are slogans, formulaic contrasts, and decoders or languages written as agents.

| Text | Problem | Rewrite |
|---|---|---|
| L20 "The hypothesis survives its test." | Formulaic, and overstates given Appendix A | "The registered contrast supports the hypothesis; by our own rule its label is exploratory until the detector is validated (Appendix A)." |
| L69 "A fixed k is a probe, not a way to run the model" | "X, not Y" slogan | "We use a fixed k as a controlled manipulation. At k = 4 Spanish MGSM accuracy is 12.0%, too low for use; the decoder Fast-dLLM v2 ships with is Threshold." |
| L72 "It pays in passes instead." | Slogan sentence | Merge into L73: "Its cost appears in forward passes: per output word it needs ..." |
| L75 "under a fixed dose Spanish pays in quality, and under an adaptive rule it pays in forward passes" | Chiasmus; "pays" is a metaphor | "Our hypothesis: with a fixed k the Spanish penalty shows up as broken words and lower accuracy; with Threshold it shows up as more forward passes per word." |
| L70 "\thr regulates itself" | Treats the decoder as an agent | See §4. |
| L17 / L78 "Spanish breaks more words" | The language is not the agent | "the decoder breaks more Spanish words" / "Spanish outputs have more word breaks". |
| L77 "More exposed words, and each one more fragile." | A heading built as a slogan | "Exposure and fragility". |
| L68 "An adaptive rule moves part of the cost to forward passes." | "Cost moves" is a metaphor, and the heading states a hypothesis as fact | "With Threshold, Spanish needs more forward passes per word". |

## 9. Noticed in passing (outside the newcomer role; for the evidence checker and the lead)

- **Accuracy contrasts "not preregistered" (L65, Appendix A).** `specs/comparison_experiment/spec-final/preregistration.md` L115–120 (Q3a.1) registers exactly this difference in differences of scores, with δ of 5 pp / 2 chrF++ and a family of m = 5 that includes FLORES+. `worker/prompt-final.md` L134 later made quality descriptive. If that is the history, the text should say "registered in the first plan, made descriptive before the main runs" and list it among the deviations. "Not preregistered" is not accurate.
- **Pooled vs per benchmark.** Q3a.2 (`preregistration.md` L122–126) registered the word-break contrast per model and benchmark, with Holm correction over m = 5. The pooled single contrast comes from `prompt-final.md` L136–138. Appendix A's "Multiplicity" item covers this only in part.
- **Decision rule.** "Yes" requires the 95% interval above zero; "No" requires the 90% interval inside ±1 (`prompt-final.md` L142–146). L8 gives neither interval level.
- **Resamples.** The C2 intervals (L80–81) use 4,000 resamples (`numbers_exp1.py` L113, `N_BOOT_C2`). Section 3 says all intervals use 10,000.
- **Upper-bound note.** It originates at `numbers_exp1.py` L856 (see §6).

## 10. Required changes, most important first

- **R1 (L82, L78–80):** Fix or drop the "upper bound" clause, which contradicts Section 3, L64 and Appendix B. Report the multi-token shares at k = 4, or label 29.0 / 4.0 as k = 1, so that exposure × fragility ≈ 17.4 can be checked.
- **R2 (L61–66):** Add FLORES+ to the accuracy paragraph, or say why it is left out; Appendix C shows a larger Spanish drop. Fix the sign wording "larger by −14.5", and reconcile the paragraph with Section 5, L75.
- **R3 (L7–8, L20):** State the full registered rule (interval levels; what counts as support, refutation and undecided). Add one sentence saying that the label is exploratory by the paper's own rule and that the metric changed after the pilot.
- **R4 (L5–7):** Explain the 2.36 breaks at k = 1 (order, detector floor) as the reason the test is a rise. Replace or define "dose", and give the realized 3.5 tokens per pass at k = 4 in both languages.
- **R5 (Figure 2 and Table 3 captions):** State the reading. Say why x sits below k, that x is measured per panel, and that the rises of different models in Table 3 use different manipulations and cannot be compared in size.
