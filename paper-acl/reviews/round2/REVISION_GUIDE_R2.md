# Revision guide after round 2 (author decisions)

Round 2 (`reviews/round2/s*-*.md`, 24 reviews) found no round-1 item left open in most sections.
What remains are contradictions that the round-1 rewrite introduced between sections, a few wrong
sentences, and the request that each section give its result before its caveats. The guide of
round 1 (`reviews/round1/REVISION_GUIDE.md`) still binds; this file adds the decisions below.
No human has reviewed it.

## One wording for each recurring fact (use exactly these readings everywhere)

1. **The first registration.** Never "frozen preregistration". Write "the preregistration
   approved on 2 November" (its file is headed "draft" and has not changed since that date). The
   later narrowing is "the checkpoint plan". The label of the pooled contrast: the checkpoint plan
   and the published table call it Yes with an unvalidated metric; the preregistration makes a
   contrast exploratory when the detector is not validated; the paper applies the stricter rule.
2. **The pilot.** Do not say the pilot set the token caps or the batch size (both were fixed
   before it). The pilot's 50 pairs per benchmark are held out of every reported number; after the
   pilot we changed the metric (repetition left out).
3. **What was registered for the grouping rules.** At k = 4: one-per-word against plain Top-k,
   against no-adjacent-pair and against the placebo. The random-paced contrast was not registered.
   The arms ran at k = 2 after the main runs. Section 5 is exploratory except the registered
   FLORES+ word-break test of PARD against L2R (checkpoint 4).
4. **Random-paced.** Call it "a count-matched control" (it commits as many tokens per step as
   one-per-word; it is not blind to words). Not "pace control".
5. **No-adjacent-pair.** It is not "blind to words" in effect: a word's pieces are adjacent, so it
   cuts same-word co-commits (give `mech.nap.es.cocommit.share` beside plain and one-per-word).
6. **Commit order.** Evidence: at one token per step, words whose pieces were committed out of
   left-to-right order are `order.k1.es.out.share`% of the Spanish multi-token words and hold
   `order.k1.es.breaks.out.share`% of the breaks. Under one-per-word they hold
   `order.opw.es.breaks.out.share`% of the remaining breaks, so order accounts for part of what
   remains, not all. The share of remaining breaks on words with no co-committed pieces
   (`mech.opw.es.breaks.notco.share`) is a manipulation check of the rule, not evidence for order:
   never use it as such. Reading, always marked as a hypothesis: commit order is a second
   mechanism. Abstract, introduction and conclusion must not say that the remaining breaks "are"
   or "fit" order; they say "part of them falls on words committed out of order".
7. **The frontier and the AR level.** L2R is at the level of the AR model
   (`wb.pooled.l2r.vsqwen.es.*` contains zero); PARD stays above it (`wb.pooled.pard.vsqwen.es.*`).
   Write that, not "near the AR level" for both.
8. **The operating point.** Wherever the +7.75 contrast appears in abstract, introduction or
   conclusion, the Threshold contrast (`t37thr.pooled.*`, inside the margin, at tau = 0.9 and about
   1.6 tokens per pass against 3.5 at k = 4) appears in the same or the next sentence.
9. **The extra gap.** One range in abstract, introduction, conclusion and limitations: the extra
   gap of L2R, `gap.fdl2r.extra` (final-answer extractor) to `decomp.mgsm.gl2r` (standard
   extractor). PARD's values stay in Section 6 and its table. The registered estimates are both
   G(L2R) and G(PARD) (standard extractor); the table marks both.
10. **NLD-3B across modes.** "No detectable change of the gap" holds on MGSM with the final-answer
    extractor. On FLORES+ into Spanish the registered paired difference between PARD and the AR
    mode is large and negative (`nld.dchrf.flores.pard.es.*`, against `nld.dchrf.flores.pard.en.*`
    in English; first-line scorer; the confidence-ordered decoders do not show it:
    `nld.dchrf.flores.k4.es.*`). Section 7 must report it in one or two sentences, with the caveat
    that the first-line cut scores a preamble when the output opens with one (Section 6) and that
    we have not rescored these outputs. Abstract and conclusion say "on MGSM".
11. **Languages and forward passes.** Count on the ten languages with usable outputs (Telugu
    aside): "in eight of the nine other languages \pard saves a smaller share of forward passes
    than in English; Swahili, with most outputs cut at the length cap, saves as much". Say that
    these are point estimates of a ratio without intervals.
12. **Two runs of the base model.** The two NLD-3B runs that differ by `ft.m0repro.dacc.es` points
    differ in code revision and batch composition, not only in "run variation". Say "two runs of
    the same model and decoder, made under different code revisions and batch composition".
13. **The planned rerun.** It covers the plain Top-k k = 2 cell (and a PARD replicate) on another
    machine; it does not rerun Threshold. Do not write that a planned rerun will test the
    confidence cells of the square.
14. **NLD-3B training.** Wherever the training of NLD-3B is described: an AR stage
    (`lit.nld.stage1` billion tokens) and then a joint stage (`lit.nld.stage2` billion).
15. **Tokens per pass under PARD.** "Spanish gets fewer tokens per pass than English under PARD"
    is true on MGSM and FLORES+ and not on IFEval: say "on MGSM".

## Form

- Result first: each results paragraph opens with what was found (one sentence with its number
  and interval), then how it was tested, then the caveats. The round-2 newcomer reviews propose
  opening sentences: use them where they are accurate.
- Do not add length. Your revised file must not be longer than the current one (word count from
  `python analysis/keys_used.py <file>`); if a fix needs words, cut weaker sentences in the same
  section and list them under "Cut" in your response file.
- Everything else as in `reviews/round1/FIX_BRIEF.md` (numbers only through registered keys, no
  literals, citations only from the reading logs, style rules, files you may edit).
