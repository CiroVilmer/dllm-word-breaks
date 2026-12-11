# Section 6 (RQ3: What Remains?): newcomer review, round 1

**Summary (five lines)**
1. I could follow the Fast-dLLM v2 vs Qwen2.5-7B story. The section tells it with four names for one quantity ("exceeds", "more", "widening", "gap minus ref.", "extra Spanish deficit") and four widening numbers (+16.5, +15.0, +13.0, +10.0), and it never lays them out together.
2. The most serious problem for a reader: the "reference" in Table 5 means two different things. For Fast-dLLM v2 it is a different model (the pre-conversion source). For NLD-3B it is the same weights in AR mode. So "conversion widened the gap; joint training did not" compares a training effect with a decoding effect.
3. The two extractors are explained in Section 3 but not in Section 6. The section never says why Table 5 switches extractor, why the headline uses L2R and not PARD, or that the extractor moves Qwen2.5-7B's English score by 10.5 points (79.0 vs 89.5).
4. The "three hypotheses" are clearly flagged as unproven. The third is a caveat, not a hypothesis. "Is known to" overstates Vu et al. None of the three says what would refute it.
5. Table 5 cannot be read alone: its caption does not say the reference differs between blocks, that the same runs score differently in Table 4, that the analysis is exploratory, or the n.

---

## 1. What I understood, as a reader new to dLLMs

After two readings I reconstructed this:

- **gap** = English minus Spanish MGSM accuracy, in points. Positive means Spanish is behind.
- **extra gap** ("Gap minus ref.") = gap of a row minus gap of its reference row.
- **Fast-dLLM v2 block:** the reference is Qwen2.5-7B, the AR model Fast-dLLM v2 was trained from. Its extra gap is the effect of the conversion, plus whatever the decoder adds.
- **NLD-3B block:** the reference is NLD-3B's own AR mode, with the same weights. Its extra gap is the effect of the decoding mode only.
- **Registered decomposition (standard extractor):**
  - extra gap under PARD = extra gap under L2R + planner part
  - +16.5 = +15.0 + 1.5
  - With the Table 4 numbers: 20.0 (PARD gap) = 3.5 (already in Qwen) + 15.0 (conversion, one token per pass) + 1.5 (parallel commits).
  - With the final-answer extractor: 21.5 = 8.5 + 10.0 + 3.0.

I had to rebuild this accounting myself from Tables 4 and 5. The section's main result is this decomposition, and it never states it in one place. Those numbers are my arithmetic on table cells. The evidence checker should confirm them, and the +3.0 planner part under the final-answer extractor has no interval in the paper.

## 2. The five terms the lead asked about

| Term | Where defined | Did I understand it in Section 6? | Problem | Fix |
|---|---|---|---|---|
| **gap** | Only in the Table 5 header "Gap (en − es)". The Question paragraph uses "word-form gap" and "the rest of the gap" in consecutive sentences. | Only after reading Table 5. | "Gap" names two things in the first two sentences: the word-break excess and the accuracy difference. "The rest of the gap" reads as the remainder of the word-form gap. "Spanish–English gap" suggests es − en, but it is en − es. | Define it once in the Question paragraph: "We call gap the English minus the Spanish accuracy; positive means Spanish is behind. Under PARD it is 20.0 points." Do not use "gap" for word form in this section; say "Spanish excess of word breaks". |
| **extra gap** | Never named. The text uses "exceeds ... by", "+10.0 more", "widening", "Gap minus ref." (Table 5), "how much wider the gap is" (caption) and "extra Spanish deficit" (FLORES+ paragraph). | Yes, but only by working out that all six phrases are one formula. | Six phrasings for one quantity. A newcomer will wonder whether "extra Spanish deficit" in chrF++ is a different construct. | Name it once with a formula, e.g. "the extra gap of a model, its gap minus that of its reference", then use only that name, in the text, the caption and the column header ("Extra gap"). |
| **source model** | Table 2 ("AR (source of Fast-dLLM v2)"), Section 3 ("same tokenizer, same starting weights"), Table 4 ("AR source model"). | Yes. | The section never reminds me that Qwen2.5-7B is decoded autoregressively. So "Fast-dLLM v2 with L2R minus Qwen2.5-7B" changes both the weights and the decoder (block attention, one token per pass at the frontier, against causal AR). | One clause: "Qwen2.5-7B decoded autoregressively, the model Fast-dLLM v2 was trained from". Then say why L2R is the right comparison row (see Section 3 of this review). |
| **conversion** | Section 2 ("converts a pretrained AR model into such a block model") and Section 3 ("about 1.31 billion tokens of instruction data and a diffusion objective alone"). | Yes. | Section 6 treats "the conversion" as one treatment. The three hypotheses only make sense once the reader recalls that it bundles English-only data, a diffusion-only objective and an attention change. Its name for the data, "conversion dataset", is new. | In "The gap against the source model", add: "The conversion continued training Qwen2.5-7B-Instruct on about 1.31 billion tokens of instruction data with a diffusion objective alone (Section 3)." Then "its conversion data" in the hypotheses refers back to it. |
| **jointly trained** | Section 2 ("trains one set of weights with AR and diffusion objectives jointly") and Section 3 ("NLD-3B starts from an AR model (Liu et al., 2026) and continues with a joint AR and diffusion objective"). | Partly, and the section misled me. | Section 3 says NLD-3B also starts from an AR model. It is also a conversion; it just keeps an AR loss. The headings set up "converted" against "jointly trained" as if they were exclusive. The NLD-3B rows do not measure what that training did to the gap, because NLD-3B's source model (Liu et al., 2026) was not run (`reviews/methods-factsheet.md` lines 20-25: the AR reference is "same hf_id and revision", i.e. the same weights). | Say "a conversion that keeps an AR loss (NLD-3B)" vs "a conversion with a diffusion loss alone (Fast-dLLM v2)". State explicitly: "For NLD-3B we did not run the model it started from, so its rows compare decoding modes, not training recipes." |

## 3. Why two answer extractors, and what to take from the two numbers

What Section 3 tells me:
- The standard extractor takes the last number of the output. It was used for the Fast-dLLM v2, Qwen2.5-7B and LLaDA-8B runs.
- The final-answer extractor was written because the standard one misread NLD-3B's LaTeX.
- Neither has been validated.

All of this is clear in Section 3. In Section 6, a reader who skipped Section 3 or forgot it is left with three questions.

1. **Why does Table 5 switch extractors?** The text says only "Table 5 repeats the comparison with the final-answer extractor for all models". The reason, that the NLD-3B rows need it so every row uses one scorer, is not stated. Say it.
2. **Which planner carries the headline, and why?** The registered number is for PARD (+16.5). The range in the introduction, and in "+10.0 or +15.0", is for L2R. The +15.0 appears for the first time in that sentence, with no interval. It is in `results/comparison-final/checkpoint-4/analysis/tables/decomposition.csv` as g_l2r = 15.0 [6.5, 23.5]. I worked out that L2R is the natural headline because it commits one token per pass, so its extra gap contains no parallel decoding. The text should say so.
3. **What does the reader learn from the two numbers?** The section says "its sign does not [depend on the extractor]" and "we do not compare the English scores". The second sentence puzzled me: why would I compare them, and what goes wrong if I do? The tables answer it, and the text should too:
   - The extractor mostly moves Qwen2.5-7B: English 79.0 (standard) against 89.5 (final-answer), Spanish 75.5 against 81.0.
   - The Fast-dLLM v2 cells move by 1.5 to 3.0 points.
   - So the Qwen2.5-7B gap is +3.5 or +8.5, and that is what makes the extra gap +15.0 or +10.0.
   - Under both extractors, Spanish accuracy falls from Qwen2.5-7B to Fast-dLLM v2 with PARD: by 12.0 points (75.5 to 63.5) or 16.0 (81.0 to 65.0).
   - English moves by +4.5 or −3.0, which is why "which one is ahead changes".
   - That is a useful, extractor-robust statement: the widening comes mostly from Spanish. (Derived by me from table cells; the intervals are not in the files I opened.)

**Suggested paragraph** (replacing the sentences from "Table~\ref{tab:gap} repeats" to "changes with the extractor"):

> **Two answer extractors.** The NLD-3B rows below need the final-answer extractor (Section 3), so Table 5 rescores Qwen2.5-7B and Fast-dLLM v2 with it as well; this analysis was not registered. The extractor changes Qwen2.5-7B most: its English score is 79.0 with the standard extractor and 89.5 with the final-answer one, so its gap is +3.5 or +8.5 points. The extra gap of Fast-dLLM v2 with L2R is therefore +15.0 [+6.5, +23.5] or +10.0 [+1.5, +18.5]. Neither extractor has been checked against human labels, so we read the sign, positive under both, and a size between 10 and 15 points. Under both, the widening comes mostly from Spanish: from Qwen2.5-7B to Fast-dLLM v2 with PARD, Spanish accuracy falls by 12.0 or 16.0 points [CI], English moves by +4.5 or −3.0 [CI].

## 4. Are the three hypotheses clearly marked as unproven?

**What works:**
- The heading says "three hypotheses".
- The first sentence, "We cannot separate the causes, because we never converted a model ourselves", is honest and clear.
- "Su et al. argue" and "suggests ... and does not prove it" are worded as hypotheses.

**What does not:**
- **"Is known to degrade"** turns a scoped finding into a general law. The reading log (`bib/group3-reading.md`, row vu2022forgetting and note 5) says Vu et al. studied mT5 on summarization with full-model tuning, and the forgetting showed up as output in the wrong language. Rewrite: "Vu et al. (2022) report that tuning mT5 on English summarization alone makes it generate in the wrong language when asked for another."
  - This also gives a prediction you can check in stored outputs: does Fast-dLLM v2 answer Spanish problems in English? I saw `results/cp4-dllm-mgsm/summary_language_fidelity.csv`, which seems to cover the Fast-dLLM v2 MGSM cells. Under its `strip_math` reading, one of 200 Spanish PARD outputs is labelled English. I did not check the metric's definition. If the authors trust it, one sentence would sharpen hypothesis 1: the mechanism, if data, is not language switching.
- **The second hypothesis lacks the step that links it to Spanish.** The evidence quoted (69.5 against 61.4 on English IFEval) is a loss in English. A newcomer asks: why would the objective widen a Spanish–English gap rather than lower both languages equally? Add: "That evidence is in English; the objective would explain a wider gap only if what it discards is discarded more in Spanish, which we have not tested."
- **"Third" is not a third hypothesis.** It is a caveat about the NLD-3B contrast. Either retitle the paragraph "two hypotheses", with the caveat as its own sentence, or state an actual third candidate. Su et al.'s intro, as quoted in the reading log, also names the attention change ("replacing its attention structure"), if the authors want one.
- **No hypothesis says what would refute it.** One sentence would do: "A conversion run with Spanish data added would test the first; one that keeps a next-token loss would test the second. We ran neither."
- **The NLD-3B evidence cannot bear on hypothesis 2 as written.** NLD-3B's rows compare AR mode and diffusion mode of the same weights after joint training. Its source model was not run. So "the contrast between Fast-dLLM v2 and NLD-3B suggests that joint training protects a second language" is weaker than "suggests": the comparison that would show protection (NLD-3B against the model it started from) does not exist.
  - The like-for-like comparison is small in both models: Fast-dLLM v2 L2R → PARD is +1.5 [−2.0, +5.5], and NLD-3B AR → PARD is −0.5 [−6.0, +5.5]. Same weights, the decoder changes in each.
  - The same overreach is in Table 5's caption ("running NLD-3B as a diffusion model did not") and the Conclusion ("joint training did not").

**Suggested paragraph:**

> **Why the conversion widens the gap: two hypotheses.** We did not convert a model ourselves, so we cannot separate the causes. *Data:* the Fast-dLLM v2 paper mentions no language other than English, and a language identifier found no Spanish record among 1,600 sampled records of its conversion data. Vu et al. (2022) report that tuning mT5 on English summarization alone makes it generate in the wrong language. *Objective:* Su et al. (2026) argue that replacing next-token prediction with a diffusion objective can discard knowledge of the AR model, and Wu et al. (2025a) report 69.5 on English IFEval when the same data is used with next-token prediction, against 61.4 with the diffusion objective. That evidence is in English; the objective explains a wider gap only if it costs Spanish more. A conversion with Spanish data would test the first hypothesis, and one that keeps a next-token loss the second; we ran neither. NLD-3B keeps an AR loss, but it differs from Fast-dLLM v2 in size, source model and data, and we did not run the model it started from, so it does not test the second hypothesis.

## 5. Can Table 5 be read alone?

| Check | Verdict | Detail |
|---|---|---|
| Axes, units | Mostly | "MGSM accuracy (%)" is in the caption. The gap columns are in points, but the caption does not say so. |
| Legend, codes | Partly | "es" and "en" are not expanded in this caption (Table 4's caption does). "Gap minus ref." is cryptic: "ref." of what? |
| What the reference is | **No** | "the AR reference of the same family" hides the asymmetry. For Fast-dLLM v2 the reference is a different model (pre-conversion); for NLD-3B it is the same weights in AR mode. "Family" suggests the two blocks measure the same thing. |
| Why these numbers differ from Table 4 | **No** | The same Fast-dLLM v2 PARD run reads 63.5 / 83.5 in Table 4 and 65.0 / 86.5 in Table 5, on the same page. The caption should say that Table 4 uses the standard extractor. |
| Registered or exploratory | **No** | The text says this analysis was not registered; the caption does not. |
| n | **No** | 200 item pairs per row (registry `gap.*`) is not stated. |
| Unvalidated extractor | No | One clause would cover it. |
| Reading stated | Yes, but it overreaches | "Converting ... widened the gap; running NLD-3B as a diffusion model did not" sets two non-parallel comparisons side by side as if one answered the other. |
| Registered result present | **No** | The section's registered number (+16.5, standard extractor) is in no table. A reader must rebuild it from Table 4 (20.0 − 3.5). |
| Grayscale, Spanish vs English | Yes | No colour; the languages are separate columns. |
| Legibility | Weak | The intervals are in `\scriptsize` inside a column-width table. In `page-07.png` they are barely legible, and in print they will be about 5 pt. |

**Suggested layout.** Add a standard-extractor column so that Table 5 holds the whole extractor comparison:

| | es | en | Gap (en − es) | Extra gap, final-answer | Extra gap, standard |
|---|---|---|---|---|---|
| Qwen2.5-7B, AR | 81.0 | 89.5 | +8.5 [..] | reference | reference |
| Fast-dLLM v2, L2R | 67.0 | 85.5 | +18.5 [..] | +10.0 [+1.5, +18.5] | +15.0 [+6.5, +23.5] |
| Fast-dLLM v2, PARD | 65.0 | 86.5 | +21.5 [..] | +13.0 [+4.5, +21.5] | +16.5 [+8.0, +24.5] (registered) |
| NLD-3B, AR | ... | | | reference | n/a (misreads LaTeX) |
| ... | | | | | |

**Suggested caption:**

> Table 5: MGSM accuracy (%) of Spanish (es) and English (en), 200 item pairs per row, the gap (English minus Spanish, points) and the extra gap (the row's gap minus that of its reference). The references differ: for Fast-dLLM v2 it is Qwen2.5-7B, the AR model it was converted from; for NLD-3B it is the same weights decoded in AR mode. Accuracy uses the final-answer extractor for every row, so Fast-dLLM v2 scores differ from Table 4 (standard extractor); neither extractor is validated. Exploratory except the standard-extractor extra gap under PARD. 95% paired bootstrap intervals. Fast-dLLM v2 has a wider gap than its source model under both planners and both extractors; in NLD-3B, diffusion decoding does not change the gap.

## 6. Terms used in Section 6 without a definition there

- **"word-form gap"** (Question): it was only loosely used at the end of Section 5. Say "the Spanish excess of word breaks (0.33 per 100 words under PARD against 2.38 under Threshold, Table 4)". "Removes" is also strong: Table 4 still shows +0.33. Prefer "nearly removes".
- **"relevance threshold"**: not defined anywhere. Section 4 says "margin" for the same idea. Say "the smallest difference we decided before the runs to treat as relevant", and state the decision rule.
- **"decomposition"** and **"the part that depends on the planner"**: the second term of the decomposition (+15.0) is never given. See the rewrite in Section 10.
- **"conversion dataset"**: link it to the "1.31 billion tokens of instruction data" of Section 3.
- **"a language identifier"**: which one? It is fastText lid.176 according to the repo. Name it or cite the appendix.
- **"extra Spanish deficit"**: the same construct as "Gap minus ref.", in chrF++. Use one name.
- **"pooled"** (MGSM and IFEval): Section 3 says how the bootstrap resamples. It does not say how the point estimate weights 200 MGSM items against 491 IFEval items.
- **"AR reference of the same family"** (caption): "family" is undefined.

## 7. Sentences I had to read twice, with rewrites

1. *"Is the rest of the gap a cost of committing several tokens per pass, or does it sit in the model?"* The meaning of "the rest of the gap" is unclear, and "sit in the model" is a metaphor.
   - Rewrite: "Two explanations remain: committing several tokens per pass still costs Spanish accuracy, or the weights of Fast-dLLM v2 are weaker in Spanish whatever the decoder. We test the first by changing only the decoder, and the second against the AR model Fast-dLLM v2 was converted from."
2. *"the accuracy difference is not distinguishable from zero, although 200 MGSM items alone could not rule out an effect of the size of the threshold."* The pooled interval [−0.87, +2.32] already passes +2, so the pooled data cannot rule it out either. "Alone" implies they can.
   - Rewrite: "The accuracy difference includes zero, and its upper end just passes the 2-point threshold, so a small cost of parallel commits is not ruled out."
3. *"the part that depends on the planner is +1.5 [−2.0, +5.5]."*
   - Rewrite: "Of these 16.5 points, 15.0 [+6.5, +23.5] are already there with L2R, which commits one token per pass; parallel commits under PARD add 1.5 [−2.0, +5.5]."
4. *"The size of the widening depends on the extractor, +10.0 or +15.0 points, and its sign does not."* Which planner? And where does +15.0 come from? Name L2R and give the +15.0 interval. See the rewrite in Section 3.
5. *"We do not compare the English scores of the two models: which one is ahead changes with the extractor."* See the rewrite in Section 3: state the extractor-robust Spanish drop instead of a refusal.
6. *"Running this model as a diffusion model costs Spanish nothing that we can measure."* It is about the gap, not Spanish alone, and the interval is ±6 points.
   - Rewrite: "Diffusion decoding changes NLD-3B's gap by −0.5 points [−6.0, +5.5]: no change is detectable, though one of a few points cannot be ruled out."
7. *"Third, the two models differ in size, base model and training data as well as in training recipe, so the contrast ... suggests that joint training protects a second language and does not prove it."* This sentence is 38 words long, "Third" announces a hypothesis that does not come, and "protects a second language" is a metaphor. See the rewrite in Section 4.
8. *"Without the pairs that have one, the extra Spanish deficit of Fast-dLLM v2 against Qwen2.5-7B on FLORES+ goes from +4.05 to −0.32 chrF++ (718 of 962 pairs remain)."* Three questions: pairs that have one where? Which planner? With what intervals? The source (`results/comparison-final/checkpoint-4/analysis/flores/contrasts.csv`, rows G(L2R)) says the subset is "no preamble in any cell", the planner is L2R, and the intervals are [+2.67, +5.45] and [−1.03, +0.42].
   - Rewrite: "On FLORES+, the extra gap of Fast-dLLM v2 with L2R against Qwen2.5-7B is +4.05 chrF++ [+2.67, +5.45] over 962 pairs. On the 718 pairs where no compared output opens with a preamble it is −0.32 [−1.03, +0.42]."

## 8. Missing steps in the argument

1. **The control paragraph tests the wrong quantity for its conclusion.** The question is about the gap. The registered Spanish-only contrast (L2R − PARD in Spanish) says whether parallelism costs Spanish accuracy, but a cost shared by both languages would leave the gap unchanged. What answers "does the planner explain the gap" is the interaction, the change in the gap from L2R to PARD: +1.5 [−2.0, +5.5] on MGSM. It appears one paragraph later, under another name. Move it into the control paragraph and close with a magnitude: even the upper end, +5.5, is about a quarter of the 20-point gap (my arithmetic). "The planner does not explain the gap" then becomes "parallel commits explain at most a quarter of the gap, and most likely much less".
2. **Why L2R vs Qwen2.5-7B isolates the conversion.** State that L2R commits one token per pass, so its extra gap has no parallel decoding in it. Also state what it still contains: a different decoder and attention pattern from AR decoding.
3. **The NLD-3B comparison is not the analogue of the Fast-dLLM v2 one** (Section 2 of this review). Without this step a reader takes away "joint training protects Spanish", which the data cannot show.
4. **No closing accounting.** End the section with one sentence: "Of the 20.0-point gap under PARD (standard extractor), 3.5 points were in Qwen2.5-7B before conversion, 15.0 appeared with the conversion, and 1.5 [−2.0, +5.5] come from parallel commits; with the final-answer extractor, 8.5, 10.0 and 3.0." That sentence answers the section's own question.
5. **The FLORES+ extra gap is only reported in order to be explained away.** The section never states the conversion's effect on translation as a result. It appears for the first time inside a "caveat". Report it as a result: on FLORES+, the extra gap is mostly a preamble habit. Or move the paragraph to Appendix C, which already has "Translation preambles". As it stands, it reads as a detour from MGSM.
6. **No example of a preamble.** One quoted Spanish opening (e.g. the model's own words, with a gloss) would let the reader see what is being removed. Also give the English shares (5.5% and 4.7%, Appendix C): they show that the habit is Spanish-specific, which is the point.
7. **Selection in the no-preamble subset.** The 718 pairs are selected by an output property. One clause: "a subset selected by output, so this is a check, not an estimate of the deficit."
8. **0 of 1,600 needs a reading.** For example: "so Spanish is at most about 0.2% of the sampled records (95% upper bound)". That is my rule-of-three arithmetic (3/1600); the authors should confirm the bound they prefer.

## 9. Paragraph scorecard

| Paragraph | Question stated | Hypothesis stated | What would refute it | Result with interval | Reading |
|---|---|---|---|---|---|
| Question | Yes, but uses a metaphor ("sit in the model") | Two alternatives, implicit | No | 63.5 / 83.5, no interval (a descriptive cell; acceptable) | n/a |
| A control with the weights fixed | Implicit | Yes ("L2R should score higher than PARD in Spanish") | Thresholds given (2 points, 1 chrF++), but the decision rule is not | Yes (+0.72 [..], +0.40 [..]) | Overreaches: "the planner does not explain the gap" rests on a Spanish-only contrast, not on the gap |
| The gap against the source model | Yes ("how much of the gap was there before") | Not stated (that conversion widened the gap) | Not stated (e.g. an extra-gap interval containing zero) | Partly: +16.5, +1.5, +8.5 and +10.0 have intervals; +15.0 and the standard Qwen gap +3.5 do not | "Sign robust, size not": correct, but which planner is meant is unclear |
| A jointly trained model keeps its gap | No | No | No | Yes (−0.5 [−6.0, +5.5]) | Heading ambiguous ("keeps its gap" reads as "still has a gap"); "costs Spanish nothing" overstates a ±6 interval |
| Three hypotheses | Yes (heading) | Yes, flagged as unproven | No | One number from us (0 of 1,600), the rest reported by others | "Suggests ... does not prove": fine in tone, but based on a non-parallel comparison |
| A caveat on translation scores | No | No | No | **No intervals** (they exist in the CSV) | Clear and useful, but it is a result presented as a caveat |

## 10. AI-sounding prose and slogans

The prose is mostly plain, with numbers inline, which is good. The main tell is the short verdict sentence that closes almost every paragraph, often stronger than its interval.

| Text | Problem | Rewrite |
|---|---|---|
| Title "What Remains?" | Vague, teaser-like | "RQ3: Where Does the Remaining Accuracy Gap Come From?" |
| "does it sit in the model?" | Metaphor | "or were the weights already weaker in Spanish?" |
| "The planner does not explain the gap." | Slogan; stronger than [−2.0, +5.5] | "Parallel commits explain at most a quarter of the gap." |
| "The translation cost is real and under the threshold" | "Real" is colloquial | "The translation difference excludes zero and stays below the 1-point threshold." |
| "A jointly trained model keeps its gap." | Ambiguous: does "keeps" mean "retains a gap" or "does not widen it"? | "In NLD-3B, diffusion decoding leaves the gap unchanged." |
| "costs Spanish nothing that we can measure" | Slogan; it is about the gap | See item 6 in Section 7 |
| "protects a second language" | Metaphor | "preserves Spanish accuracy" |
| "suggests ... and does not prove it" | Formulaic contrast | "is consistent with ..., but cannot test it" |
| "its sign does not" | Formulaic "X depends, Y does not" | "positive under both extractors" |
| "Part of what looks like a translation gap is a formatting habit" | Formulaic "what looks like X is Y" | "Most of the translation deficit comes from preambles." |
| "is known to degrade" | Overgeneral | See Section 4 |

## 11. Knock-on effects outside Section 6 (for the lead)

- **Introduction, finding 3:** it quotes the L2R range "+10.0 to +15.0", while Section 6 leads with the registered PARD number +16.5. Pick one planner for the headline everywhere, and say why.
- **Conclusion:** "converting an autoregressive model to diffusion widened its Spanish–English gap, joint training did not" claims something the NLD-3B rows do not measure (Section 2 of this review). Suggested wording: "... diffusion decoding did not widen the gap of a model trained with both objectives."
- **Abstract:** "a jointly trained model matches its autoregressive mode" is correctly scoped. Keep that scope in Section 6 and the Conclusion.

## 12. Required changes, most important first

1. **The reference asymmetry** (Table 5 caption, "A jointly trained model keeps its gap", "Third, ..."):
   - State that NLD-3B's reference is the same weights in AR mode, not its source model.
   - Compare like with like: Fast-dLLM v2 L2R → PARD +1.5, against NLD-3B AR → PARD −0.5.
   - Drop "joint training protects a second language" and the caption's "did not".
2. **Define gap and extra gap once** (Question paragraph), with a formula and the sign convention, and use only those two names. Replace "exceeds", "more", "widening", "Gap minus ref." and "extra Spanish deficit".
3. **Explain the extractor switch in Section 6:**
   - Say why the switch, and why L2R carries the headline.
   - Put the four extra-gap numbers (planner × extractor, with intervals, +15.0 [+6.5, +23.5] included) in Table 5.
   - Say what the reader takes: a positive sign under both, a size of 10 to 15, the extractor mainly moving Qwen2.5-7B, the drop mainly in Spanish.
4. **Fix the control paragraph's logic:**
   - Answer "does the planner explain the gap" with the interaction (+1.5 [−2.0, +5.5] on MGSM), not with the Spanish-only contrast.
   - Rewrite "200 MGSM items alone could not rule out ..." (the pooled interval also passes +2).
   - End the section with the additive accounting of the 20-point gap.
5. **Hypotheses and FLORES+ paragraph:**
   - Retitle to two hypotheses plus a caveat.
   - Scope Vu et al. ("is known to" becomes "report ... for mT5 summarization, as wrong-language output").
   - Add the Spanish link for the objective hypothesis and what experiment would separate the two.
   - In the FLORES+ paragraph, name L2R, give the intervals [+2.67, +5.45] and [−1.03, +0.42], define the dropped pairs, and add one preamble example.

*Status of numbers I introduced:* +15.0 [+6.5, +23.5] comes from `decomposition.csv` (g_l2r); +4.05 [+2.67, +5.45] and −0.32 [−1.03, +0.42] come from `flores/contrasts.csv`. The following are my arithmetic on table cells and are not in the registry: −12.0 and −16.0 (Spanish), +4.5 and −3.0 (English), +3.0 (planner part, final-answer extractor), the 3.5 + 15.0 + 1.5 accounting, "about a quarter", and the 0.2% bound. The evidence checker should confirm them, and their intervals are still to be computed. No human has reviewed this review.
