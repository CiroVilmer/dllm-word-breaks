# Iteration 2 check (read-only)

## Summary

1. The six requests were carried out. RQ1 now opens with k = 1 and puts exposure first, RQ2 no longer reads as "this minus that" lists, and RQ3 presents NLD-3B as a check on a newer model.
2. Three new sentences claim more than the evidence supports: the "first indication" after the one-per-word arm, the Table 3 reading "the order, not the number", and the left-context hypothesis, which the PARD case contradicts.
3. One older claim is contradicted by our own reading log: "default" for the Fast-dLLM v2 threshold (group1-reading.md, note 3: main tables use threshold 1, and 0.9 is the speed setting). The new intro sentence repeats it.
4. One caveat was lost and must come back: LLaDA and NLD are not replications. The +14.5 upper end must also return. Four other dropped numbers belong in the appendix.
5. Two appendix pointers went stale (the truncation paragraph, and Table square-steps saying "an effect is their mean"). The NLD training claims are supported, except "diffusion objective alone".

## Problems

| Where | Kind | Severity | Exact fix |
|---|---|---|---|
| 05 "Repairing word form does not detectably repair the answers, a first indication that the Spanish accuracy gap does not come from broken words" | OVERCLAIM | must fix | The interval reaches +14.5, about the size of the gap, and the arms measure Spanish accuracy, not the gap. Replace the sentence with: `\emph{Repairing word form does not detectably repair the answers} (the interval reaches \N{armsb.opw.score.mgsm.es.hi}), a first hint that the gap is not about broken words; Section~\ref{sec:rq3} tests the planner.` |
| 05 "So the accuracy that parallel decoding loses goes with the order of commits and not with their number" and the heading "the order, not the number of tokens" | OVERCLAIM | must fix | The interaction shows that the number of tokens costs accuracy under confidence order, so it is not "not the number". Sentence: `So several tokens per step cost Spanish accuracy under confidence order but not from the left (interaction ...` (rest unchanged). Heading: `Reading Table~\ref{tab:square}: parallelism costs only under confidence order.` |
| 05 "and English from 76.5 to 73.0" | OVERCLAIM | should fix | The paired step is -3.5 [-7.5, +0.0] (Table square-steps). Write: `and English from \N{score.mgsm.k1.en}\% to \N{score.mgsm.thr.en}\%, an interval reaching zero.` |
| 05 "so no token is written before the text on its left" and "We read the left context as the reason, a hypothesis." | UNCLEAR / OVERCLAIM | must fix | Tokens committed in one PARD pass do not see each other. Placed after the PARD cost, the hypothesis sentence reads as the reason for that cost. First sentence: `so each token is predicted after the text on its left, except tokens committed together in one \pard pass.` Second: `We hypothesize that the written left context keeps word form; tokens \pard commits together lack it.` |
| 04 "Spanish also rises more than English for \llada and \nld, models with another window, batch size and tokenizer" | LOST | must fix | `... for \llada and \nld (Table~\ref{tab:contrast}), which differ in window, batch size and tokenizer, so they are not replications.` Trade: drop "(Table~\ref{tab:contrast})" from the end of the sentence. |
| 04 "What remains per word is small next to the exposure: Spanish has many more words that can break." | OVERCLAIM | should fix | 2.2 [1.7, 3.1] excludes 1. Write: `Per word that can break, Spanish still breaks about twice as often, a smaller factor than exposure.` |
| 01 "Committing several by confidence is how \fdv decodes by default"; 04 "\thr, the default rule of \fdv"; 00/01/08 "default threshold rule"; 08 "the default of \fdv" | WRONG (against the source) | must fix | Intro: `Committing several by confidence is the speed setting of \fdv \citep{wu2025fastdllmv2}, what we call parallel decoding.` Elsewhere: "the default threshold rule" becomes "the threshold rule", and "the default rule of \fdv" becomes "the rule of \fdv's speed setting". In 08, delete ", the default of \fdv,". |
| 06 "These extra gaps are planned estimates without a test" (now follows the final-answer +10.0) | INCONSISTENT | should fix | Table gap marks only the standard-extractor extra gaps as planned. Write `With our final-answer extractor (exploratory) the extra gap...` and `The standard-extractor extra gaps are planned estimates without a test, written after...` |
| 06 "and a diffusion objective alone" | OVERCLAIM (unsourced) | should fix | The reading log records the pipeline, data and tokens but no statement about the loss. Write: `\fdv was trained from its AR model on about \N{lit.fdv2.tokens} billion tokens with block diffusion \citep{wu2025fastdllmv2}.` |
| 06 "Its gap is small and does not widen under diffusion decoding" | OVERCLAIM | should fix | `Its gap is small and does not detectably widen with \pard:` (Limitations says the interval allows 5 points). |
| 07 "none of that size in \nld, a newer model with a much longer conversion to diffusion, so we examine" | OVERCLAIM (implied cause) | minor | `... a newer model with a much longer conversion, among other differences, so we examine ...` |
| 00 "words committed out of order hold 60.8% of the Spanish breaks" | UNCLEAR | should fix | Without the share of words, 60.8% cannot be read. Write: `words committed out of order (\N{order.k1.es.out.share}\% of multi-token words) hold ...` Trade: "suggesting order as a second cause" becomes "suggesting a second cause: order". |
| 10b Truncation: "Section~\ref{sec:rq1} gives the contrast without these pairs." | BROKEN POINTER | should fix | `Appendix~\ref{app:metric} gives the contrast without these pairs.` |
| 10b "gives the two steps of each effect of Section~\ref{sec:rq2}; an effect is their mean", and the same sentence in the tab-square-steps caption | BROKEN POINTER | minor | Section 5 now reports only the interaction. Write: `Table~\ref{tab:square-steps} gives the differences between the cells of Table~\ref{tab:square}.` Drop the caption sentence (in analysis/tables.py, since the table is generated). |
| 08 "saves fewer passes than in English in eight of nine" | INCONSISTENT | minor | Add "(point estimates)", as the intro and Section 7 have. |
| 05 heading "keeps word form and part of the parallelism" | UNCLEAR | minor | The text says PARD commits 1.76 tokens per pass against 1.71 for \thr in Spanish. Write "and most of the parallelism of \thr". |
| 05 "Our English results agree with theirs in sign" | UNCLEAR | minor | "In sign" has lost its referent. Write: `Both put the frontier above confidence order, but we cannot explain our lower confidence-order cell; the machine is one candidate.` |
| 09 "...(+0.47); At $k = 8$" | typo (older) | minor | "; at". |

## What was removed in Sections 4 to 7

- **ESSENTIAL:** "not replications" (fix above) and the +14.5 upper end (inside fix 1, same length).
- **APPENDIX, not held now. Add:**
  - **App. G "Order of commits":** `Under \opw, out-of-order words hold \N{order.opw.es.breaks.out.share}\% of the remaining Spanish breaks.`
  - **App. C "Conversion data":** `\fdv answers in Spanish: \N{fid.mgsm.l2r.es}\% of its \ltr MGSM answers pass a language check.` Dropping Vu et al. is fine.
  - **Table gap caption:** `From \qwen to \fdv-\ltr, Spanish accuracy falls under both extractors (\N{gap.fdl2r.des.std}, \N{gap.fdl2r.des.final}); English flips sign (\N{gap.fdl2r.den.std}, \N{gap.fdl2r.den.final}).`
  - **App. H:** `Pearson over all eleven languages is \N{nld.corr.all} \N{nld.corr.all.ci}; only this interval excludes zero, and it rests on Telugu.` (This interval excludes zero; omitting it everywhere is selective.)
- **APPENDIX, already held:**
  - The co-commit shares of plain \topk, \rpaced and \nap (Table arms, which also backs "the more a rule keeps pieces apart, the fewer break": 42.6 > 33.2 > 30.8 > 7.5 > 0.3 against 8.83 > 8.65 > 7.49 > 5.33 > 3.91).
  - \opw minus \rpaced and \opw minus \nap (Figure 3a, lower block).
  - The 663 item pairs (Table arms).
  - The results without repetition loops or the length cap (Appendix metric).
  - The k = 2 rates (Figure 2a).
  - The per-language MGSM changes (Figure 2b).
- **Fine to drop:**
  - The Makarov et al. window-128 effects (+5.3, -1.9) and "our parallelism interval includes zero". The window-8 comparison is the matched one.
  - The English tokens per pass under \thr.
  - "same tokenizer and training data" in Section 7.
  - "validated by humans" in the conclusion (Limitations item 1 covers it).

## Clarity (one sentence per section, after the fixes)

- **S4:** Does parallel decoding break more Spanish words? At k = 4 Spanish rises +7.75 per 100 words more than English; the factor is the same as English's, mostly exposure; under \thr nothing is detected. Exploratory but preregistered. Clear.
- **S5:** Do same-step pieces cause it? Yes, against a placebo, but order also matters (hypothesis), and from the left word form is near the AR level. The Table 3 paragraph was the hard part; fixes 2 and 3 address it.
- **S6:** Is the gap there with one token per pass? Yes, +10 to +15 points over \qwen; only the sign holds; NLD shows a small gap. Clear.
- **S7:** Clear.

## Checked and correct

- **Numbers:** 205 `\N` macros in Sections 00, 01 and 04 to 08. The values come from the registry by construction. For about 70 of them I checked sign, direction, unit, scope and which side is subtracted against keys_all.md, and found no error. Examples: c1.\* is Spanish minus English of k4 − k1; sq.inter = (\thr − k1) − (\pard − \ltr); the 20.0 = 3.5 + 15.0 + 1.5 decomposition; exposure 23.1/3.0 × 2.2 ≈ 17.4; English arm intervals all contain zero; "only multi-token words can break" matches App. B.
- **NLD sources:** 300B joint AR + diffusion training, "stated for its model family", 1.31B tokens for \fdv and "newer" (arXiv 2509 against 2607) are supported by group1-reading.md. The gap comparison uses one extractor (final-answer) and says that the references differ.
- **Background:** the emphasized L2R sentence and the worked example are correct.
- **Pointers:** 38 cross-references checked; 2 are stale (above).
