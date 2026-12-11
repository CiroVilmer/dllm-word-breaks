# Loss audit of the 8-page cut (old `_backup/2026-12-09-v2-before-8-pages` vs new `sections/`)

Abstract and Limitations are word-for-word the same. Values are taken from `generated/keys_all.md`.

## 1. Lost content

**ESSENTIAL (4)**

- **E1. Registered secondary contrast at k = 8 (RQ1).** The old text said: "At $k = 8$, where \N{loop.pooled.k8.es}% ... loops, the registered secondary contrast is \N{t37k8.pooled.est} \N{t37k8.pooled.ci}". The value is -0.53 [-1.00, -0.03]: a registered contrast against the headline direction. It is now in neither the main text nor Limitations item 12 ("Late and adverse registrations"), so the paper reads as selective reporting.
  Restore (04-rq1, "fixed k is a probe"): `At $k = 8$, where \N{loop.pooled.k8.es}\% of Spanish samples loop, the registered secondary contrast is \N{t37k8.pooled.est} \N{t37k8.pooled.ci} (Appendix~\ref{app:prereg}).`
  Exchange: cut 04-rq1 "Most of the factor is therefore exposure, Spanish having more words that can break, and with two languages we cannot separate the language from its tokenization." The paragraph heading already says this, and Limitations item 3 has the tokenization caveat. Option with no page cost: add the restore sentence to Limitations item 12 instead.
- **E2. Dose-response across the grouping arms, and the placebo is not inert (RQ2).** The new text gives co-commit shares only for plain \topk (other machine) and \opw. Within one machine, the shares fall in the same order as the breaks: placebo 33.2% / 8.65, \rpaced 30.8% / 7.49, \nap 7.5% / 5.33, \opw 0.3% / 3.91. This is the evidence that co-commits are the mechanism. It also explains why \opw minus \nap is only -1.42, and why the placebo contrast that the abstract cites understates the effect.
  Restore (05-rq2, after the 42.6% to 0.3% sentence): `Within one machine the share is \N{mech.sb.es.cocommit.share}\% for the placebo, \N{mech.rp.es.cocommit.share}\% for \rpaced and \N{mech.nap.es.cocommit.share}\% for \nap, and breaks fall in that order.`
  Exchange: cut 05-rq2 "Our confidence-order English cell is lower than theirs, and we cannot explain it; the machine is one candidate." Limitations item 6 already says it.
- **E3. Direction of the detector's blind spot (old RQ1).** The old text said: "a wrong token in an English word more often forms a real word, which the detector misses." This bias favours the headline finding. It came from Section 4, not Sections 1 to 3, and Limitations only says "recall is unmeasured".
  Restore in Limitations item 1, which does not count toward the 8 pages: `Recall may be lower in English, where a wrong token more often forms a real word, which would inflate the Spanish excess.` If it must stay in Section 4, it can replace the noloop/notrunc sentence of 04-rq1, provided the appendix holds that sentence.
- **E4. The conclusion no longer mentions RQ4 (or \nld).** The old conclusion had the fixed-weights gap change and the 8-of-9 saving result.
  Restore (08-conclusion, end of paragraph 1): `With weights fixed, \nld's gap does not detectably change between modes, and \pard saves fewer passes than in English in eight of nine languages.`
  Exchange: delete the parenthetical numbers in conclusion sentence 2, "(\N{t37.pooled.est} \N{t37.pooled.ci}; ... default threshold rule)". They repeat the abstract and the introduction.

**APPENDIX (the appendix must hold these, at the place the main text points to)**

- app:prereg:
  - The registered-metric contrast \N{t37all.pooled.est} \N{t37all.pooled.ci}.
  - The k = 8 contrast.
  - The task-score contrasts, registered on 2 November and made descriptive later.
  - The grouping arms, registered at k = 4 without \rpaced but run at k = 2, so the all-three-intervals criterion is post hoc.
  - The RQ3 prediction ("planner share near one"): \N{decomp.mgsm.share} \N{decomp.mgsm.share.ci}, the \N{q.threshold.pp}-point threshold, and \N{q1.mi.est} pooled with IFEval.
- app:metric:
  - The noloop/notrunc contrasts with intervals and pair counts. RQ1 points here.
  - The \N{t37.excluded} IFEval pairs excluded by language.
  - The output caps per benchmark and for \nld. The new text says "length cap" and "token cap" but gives no values anywhere.
  - What counts as a repetition loop.
- app:batch:
  - The \nld and fine-tune tokens per pass, a mean over items of per-item ratios. The definition of passes per answer.
  - The replicate result, \N{q.replicate.identical} of \N{q.replicate.n} identical.
  - Batch size and code revision change outputs.
- app:bench:
  - The \thr accuracy change, \N{sq.parconf.diff} \N{sq.parconf.diff.ci}, the English interaction, and the word-break steps (`tab:square-steps`).
  - \qwen ran with HF generate and the dLLM through our loop, on one machine.
  - The truncation shares, \N{len.mgsm.l2r.es.trunc}% against \N{len.mgsm.qwen.es.trunc}%, not recomputed.
  - The IFEval extra gap, \N{decomp.ifeval.gl2r} \N{decomp.ifeval.gl2r.ci}.
  - The \nld \ltr gap and the AR-to-\ltr check.
  - The FLORES+ registered interaction \N{q2.flores.est} \N{q2.flores.ci}, and the registered contrasts rescored on the translation line. The \pard translation-line extra gap.
- app:grouping:
  - The exact \rpaced rule.
  - Arms against plain \topk, with the machine-offset reading.
  - Accuracy of \nap and of \opw against plain.
  - The English maximum.
  - The not-co-committed share of the remaining breaks.
- app:finetune:
  - M2 trains on \pard states in half of the blocks, and M2 against M1 confounds masks with teacher.
  - The learning curve and the reproduction of M0.
  - The fine-tune's word breaks and its FLORES+ tokens per pass.
  - Unmerged time \N{ft.clock.unmerged.b32}, slower than M0, against merged \N{ft.clock.merged.b32}, and the merged copy differs in outputs. The `tab:finetune` table shows only the merged time.
  - The held-out loss rise. Scaling leaves the top token unchanged.
- app:langs:
  - The cut-specific tokens per pass for Swahili.
  - The FLORES+ check at k = 4.
  - The lowest lower end of the interval with and without Bengali.
  - The \llada subset sizes and its single block.

**DROP:** the \nld stage sizes, the self-speculative mode, the domains of Xu and of Lee, the New York / Mexico City example, "dParallel/d3LLM/Mix-FT use English only", Makarov's and Hou's speed claims, the planned rerun at k = 2, the IFEval tokens per pass, the across-word order of \ltr, the right-context reading of Fig. 1, and the refutation conditions of the three RQ3 hypotheses.

## 2. Changed meaning

1. **07-rq4, fine-tune FLORES+.** Old: "chrF++ changes by \N{ft.dchrf.m2.est} ... on the extracted translation; the first-line score rises by \N{ft.dchrf.first.m2.est}". New: "chrF++ changes by \N{ft.dchrf.m2.est}". Setup defines FLORES+ as scored on the first line, and the first-line change has the opposite sign (-0.59 against +2.61). Fix: "...changes by \N{ft.dchrf.m2.est} \N{ft.dchrf.m2.ci} on the translation line."
2. **05-rq2, "What remains".** The text compares \opw (VM 2) with k = 1 (VM 1, 2.41) and no longer flags the machine change. Old: "($k = 1$ ran on the other machine; the intervals are unpaired)". Fix: restore that parenthesis.
3. **01-intro, item 3.** "gains tokens per pass from a pilot fine-tune" dropped "with a change in accuracy of \N{ft.dacc.m2.es.est} \N{ft.dacc.m2.es.ci}". Fix: append ", without ruling out a quality loss".
4. **03-setup, cost.** Tokens per pass is defined only as a ratio of sums. For \nld and the fine-tune it is a mean of per-item ratios (the old cost paragraph says so). Fix: add "(for \nld, the mean over items of each item's ratio)".
5. **05-rq2, relation to earlier work.** "Our English half agrees in sign (+8.50, -1.50)" dropped "but our parallelism interval includes zero" ([-3.50, +0.26]). Fix: restore that clause.
6. **02-background.** "Other studies of decoding order ... point the same way" claims that Zhao, Li and Ni agree that parallelism costs nothing. Old: they find that dLLMs decode near left to right and lose accuracy away from it. Fix: "...find that dLLMs lose accuracy away from left-to-right order".
7. **06-rq3.** "A multilingual model tuned on English alone often answers in the wrong language" generalizes Vu et al.'s mT5/summarization finding. Fix: "mT5 tuned on English summarization often...".
8. **06-rq3.** "the English changes ... change sign" dropped "contain zero". Fix: "...both contain zero and change sign".
9. **06-rq3, FLORES+.** "\N{q1.flores.est} \N{q1.flores.ci}, under the threshold" dropped "above zero" ([+0.29, +0.50]). Fix: "above zero but under the threshold...".
10. **04-rq1.** "the default decoder stays near its $k = 1$ level" is now the only reading of \thr. Old: "\thr keeps word form near $k = 1$; we cannot say it keeps the accuracy gap". Spanish MGSM falls 9.5 points against 3.5 in English. Fix: "...near its $k = 1$ word-break level (its accuracy: Section~\ref{sec:rq2})".
11. **01-intro, item 2.** The \opw sentence lost "at two tokens per step". "60.8% of the breaks" lost its base, "17.8% of the multi-token words", so the share cannot be judged. Fix: restore both, about 10 words.
12. **07-rq4.** "Tokens per pass tend to fall as token cost rises" lost: "Only the eleven-language interval excludes zero, and it includes Telugu." Telugu is dropped everywhere else. Fix: add that clause.
13. **08-conclusion.** "Keeping the pieces of a word in separate steps lowers the Spanish rate" lost "against a placebo (exploratory)". Fix: restore that.
14. **03-setup, Fig. 2 caption.** "Bars are 95% bootstrap intervals", but the k = 2 word-break points have none (old caption). Fix: restore "the $k = 2$ word-break points have none".

## 3. Broken thread

- **"The first experiment" (03-setup)** is never defined, because the old "three experiments" sentence is gone. Fix: "The \fdv, \qwen and \llada runs used two virtual machines...".
- **The FLORES+ paragraph of 06-rq3 has no reading.** The old heading gave it: on the translation line there is no extra gap, so the widening is an MGSM result. Fix: add "so on FLORES+ the first-line extra gap comes from preambles."
- **The scaling control of 07-rq4 lists numbers with no reading** (3.16 against 3.08). It also lost "which leaves each position's top token unchanged". Fix: add "so rescaling confidence alone reaches M2's tokens per pass".
- **The noloop/notrunc sentence of 04-rq1** has neither intervals nor a reading. "length cap", "token cap" and "repetition loop" are undefined in the main text.
- **"token cost"** is defined only by the Fig. 4 caption. **"M2 also masks"** hides that it does so in half of the blocks. **"Neither planned check passes"** says "planned" where the rest of the paper says "registered".
- **Pointers:**
  - `tab-gap`, `tab-finetune` and `tab-square-steps` are input at the end of the appendix (lines 1085 to 1087, after app:compute). The main text says that `tab:gap` is "in Appendix app:bench" and `tab:finetune` "in app:finetune". The appendix writers must place them there.
  - `tab:square-steps` is never cited. 05-rq2 should cite it: "(Table~\ref{tab:square-steps}, Appendix~\ref{app:bench})".
  - Nothing in Section 7 points to `app:langs`.
- **06-rq3:** "With \pard the gap ... is still" now has no antecedent for "still".
- **Terms that are fine:** planner, commit, frontier, sub-block, window, word break, margin, pair, cell, extra gap, placebo, count-matched, out of order (defined in Section 5, used loosely before), checked word, M0/M1/M2, the extractors, VM (defined in the table caption).

## 4. Balance

- **RQ1:** fully supported: the registered contrast, per-benchmark results, two other models, exposure. Weakest gap: the adverse k = 8 contrast (E1) and the detector's direction bias (E3).
- **RQ2:** the intervention and order evidence stay. Weakest gap: the mechanism now rests on one contrast across machines (E2). The residual-breaks comparison silently crosses machines.
- **RQ3:** the decomposition and the extractor caveat stay. Weakest gap: the FLORES+ result has lost its reading, and the truncation alternative (5.0% against 1.5%) is in the appendix only.
- **RQ4:** this RQ is starved. It is cut by about 45%, it is absent from the conclusion, and it lost its prediction (P5, from Fayyaz) and its correlation caveats. The fine-tune text has a sign trap (item 2.1) and no wall-clock caveat.

## 5. Verdict: five required changes

1. **07-rq4:** "...chrF++ changes by \N{ft.dchrf.m2.est} \N{ft.dchrf.m2.ci} on the translation line". Also add the scaling reading (section 3).
2. **05-rq2:** restore "($k = 1$ ran on the other machine; the intervals are unpaired)", and insert the E2 sentence on co-commit shares across the arms in place of the unexplained Makarov-gap sentence.
3. **09-limitations item 12** (no page cost): add the k = 8 registered contrast, \N{t37k8.pooled.est} \N{t37k8.pooled.ci} at \N{loop.pooled.k8.es}% loops. **Item 1:** add the English-recall bias sentence (E3).
4. **08-conclusion:** add the RQ4 sentence (E4), and delete the repeated parenthetical numbers of sentence 2. **01-intro, item 3:** append ", without ruling out a quality loss".
5. **03-setup:** replace "The first experiment ran" with "The \fdv, \qwen and \llada runs used". Add "(for \nld, the mean over items of each item's ratio)" to the tokens-per-pass definition.
