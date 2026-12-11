# Response to round 1, Section 3 (Experimental Setup)

Reviews: `s3-setup-arr.md` (3a), `s3-setup-evidence.md` (3e), `s3-setup-newcomer.md` (3n).
Items follow `SYNTHESIS.md` A.3 and A.0. File: `sections/03-setup.tex`.

**Length.** `keys_used.py` counts 744 words before and 1077 after (+45%). The cap was +20% (893). I could not
meet the cap and also write the items the task named (registration account, machines, both tokens-per-pass
definitions, the word-break paragraph, extractors, protocol facts, truncation). I cut everything else; the cuts
are listed below so the lead can decide what to restore or what to cut further. If more must go, cut in this
order: the FLORES+/IFEval benchmark sentences that repeat Table 1 content, the truncation sentence (it can move to
Section 4), the AR-mode NLD extractor sentence, the LLaDA subset clause.

## BLOCKER and MAJOR items

- **A.3 #1 (B, X1, registration sentence): done.** The Statistics paragraph now gives the guide's account in four
  sentences: the frozen preregistration (per model and benchmark, score and word-break contrasts, family of five,
  corrected p, all-subtype metric, validation precondition, grouping-rule contrasts at k = 4); the checkpoint plan
  (one pooled contrast, Yes/No interval rule, margin, metric changed to non-words plus splices after the pilot);
  the pooled contrast meets the Yes rule; the registration makes the label exploratory. The margin is defined
  where it first appears. Not in the text: dates, commit hashes and an anonymized link (the checker rejects literal
  dates; the guide wants the short form). They belong in Appendix A (see "For the appendix").
- **A.3 #2 (B, exploratory implication): done.** The old sentence "We mark as exploratory every analysis we did not
  register" is gone. The text says the label of the pooled contrast is exploratory and that intervals do not cover
  detector error.
- **A.3 #3 (B, X11, cost): partly done.** Both definitions of tokens per forward pass (ratio of sums for
  experiment 1; mean of per-item ratios for NLD-3B and the fine-tune), forward passes per word (prefill excluded,
  letter words), passes counted per sequence, neither is wall-clock time. "Cost a reader pays" deleted. Not done
  for length: the definition of forward passes per answer (mean of nfe_total, prefill included; Section 7 uses it);
  "first line only on FLORES+" for passes per word; the IFEval Threshold example (1.67 vs 1.57 tokens per pass,
  1.07 vs 0.91 passes per word; keys `tpf.ifeval.thr.*`, `fpw.ifeval.thr.*`) that shows why both measures exist.
  Section 7 should define passes per answer where it first uses it, or the lead can restore it here.
- **A.3 #4 (B, X10): done, one number pending.** States 10,000 resamples with the exception for the
  per-multi-token-word rates (`TODO.design.c2.resamples`), paired language versions, stratified pooled bootstrap,
  no multiplicity correction. Not stated: "chrF++ recomputed in every resample", and that single-cell intervals are
  unpaired (appendix).
- **A.3 #5 (B, X13): partly done.** The text says each table or figure that shows MGSM accuracy names its extractor.
  The captions must change (see requests). The citation to Biderman et al. stays on "the evaluation harness"; the
  reading log says that paper does not support the extractor behaviour, so I no longer attach the behaviour to it
  (see "Open for the human author").
- **A.3 #6 (B, pilot claim): done.** "A pilot of 50 pairs per benchmark set the token caps and the batch size."
  The metric change after the pilot is in the Statistics paragraph as a change, not as a use of the pilot.
- **A.3 #7 (B, "absent from a frequency list" and the non-word/splice clause): done.** Rule: no dictionary accepts
  the word, Zipf below `design.zipf` in a frequency list, not a word of the other language. The "non-word or
  splice" clause is gone. The remark that the rate does not separate splices from other non-words is only in
  Appendix B now.
- **A.3 #8 (B, Table 2 "not measured"): done as a request.** `fert.nld.{es,en}.multi` and `fert.nld.ratio.multi`
  exist; see "Table and figure requests".
- **A.3 #9 (M, word-break paragraph): mostly done.** Tokens are the model's own output tokens; only words of two or
  more tokens with no skip reason are checked; skip list; skipped words stay in the denominator (letter words,
  repeats included); cell defined; IFEval supplies most pooled words (no number: `TODO` optional below); the 28-pair
  exclusion applies to word-break rates. Not done: the reason for the exclusion (detector knows only Spanish and
  English), its effect (IFEval Threshold Spanish 4.04 without, 2.87 with; needs a key for 4.04), duplicate
  precedence. All three go to the appendix.
- **A.3 #10 (M, detector validity): partly done.** The Qwen rate is given as the reference level with intervals.
  Not done: tipping-point precision (needs a computation from the interval bound), recall blind spots (real-word
  errors, inflection; one sentence was cut for length), lexicon asymmetry (22 regional Spanish dictionaries against
  en_US plus en_GB), wordfreq version, the note that Xu and Cai's rate is human-verified and ours is not.
- **A.3 #11 (M, X6 and determinism): mostly done.** Two virtual machines of the same GPU type; which cells ran on
  each; tokens not compared across them; the replicate (`q.replicate.*`) ran on the second machine only; outputs
  depend on batch size (`batchid.es.*`, `batchid.en.*`). Not done: the M0 discrepancy between experiments
  (85.5 vs 83.5, 8 of 200 correctness flips; keys `ft.m0repro.*`), the H2 rerun, driver version. The first
  machine is cp0 and cp1 (k = 1, 2, 4, 8, Threshold, LLaDA); the second is cp2 to cp4 (grouping rules, PARD, L2R,
  Qwen), from the launch records and RESULT files. The NLD-3B and fine-tune runs are not placed on a machine in the
  text; their launch records show the same user account as the second machine, which I did not claim.
- **A.3 #12 (M, protocol facts): partly done.** Token caps (`design.maxnew.*`), first-newline cut for FLORES+. Not
  done: lm-eval prompts, chat template, Qwen given Fast-dLLM v2's prompt ids, pinned revisions, sub-block cache,
  chrF++ signature, IFEval_es not parallel (64 of 541 lists, 18 of 31 language targets) and its other counters,
  the registered IFEval sensitivity without language and length instructions (not reported anywhere; needs a run or
  a statement in the appendix). The size of the cut by language (`flores.cut.*`, L2R 18.3% es vs 6.0% en) was in
  an earlier draft and was cut for length; Section 6 can use it with the preamble caveat.
- **A.3 #13 (M, truncation): done in part.** `trunc.pooled.k4.{es,en}` for Top-k at k = 4, pooled. The registered
  DT5 sensitivity (`t37notrunc.pooled.*`, `c1.mgsm.diff.notrunc`) belongs to Section 4; per-benchmark truncation
  goes to the appendix (`trunc.{mgsm,flores,ifeval}.k4.*`).
- **A.3 #14 (M, design matrix): partly done.** One sentence on subsets (LLaDA subsets, no IFEval for LLaDA and
  NLD-3B). A "Decoders run" column in Table 2 is requested. The sign convention (English minus Spanish for scores,
  Spanish minus English for word breaks) was cut for length; the table headers carry it.
- **A.3 #15 (M, No out of reach): done.** One clause with `t37.pooled.se`.
- **A.3 #16 (M, extractors): partly done.** One sentence on what each extractor takes; Qwen English 79.0 to 89.5
  with the disagreement count (27 of 200, which I checked agrees with the 24 final-only and 3 standard-only items,
  so both scores are on the same outputs); NLD-3B AR English 9.0 vs 90.5 under the two extractors (this sentence was
  cut for length and is in the appendix list). Not done: Qwen's gap 3.5 to 8.5 (`gap.qwen.std.gap`,
  `gap.qwen.gap`; Section 6), the smoke-run n and rates (no key), naming flexible-extract.
- **A.3 #17 (M, AR control confound): done in part.** "The same tokenizer and starting weights but not the
  conversion data." The reported same-data AR baseline (IFEval 69.5 vs 61.4, `lit.fdv2.ifeval.*`) was cut for length;
  it fits Section 6.
- **A.3 #18 (M, LLaDA): partly done.** One block as long as the cap, batch 1, subsets of 50 and 240 pairs, no
  IFEval. Not done: steps 512/128 and 128/32, EOS suppression, 25% subsample wording (appendix).
- **A.3 #19 (M, equal k is not equal dose): done.** One clause in Decoding.
- **A.3 #20 (M, speed in passes; S6 timing): partly done.** Not wall-clock is stated. The point that registered
  timing holds only for L2R and PARD on FLORES+ is not made (Section 6).
- **A.0 X1, X6, X10, X11, X13: see above.** X2, X3, X4, X5, X7 to X9, X12, X14, X15 do not touch this section.

## MINOR items (A.3 #21 to #25), one list

- #21 (Table 2 content): requested, see below.
- #22 (Models paragraph): "three dLLMs and one AR model" and "main model" done; "masked-token loss only" not used
  (not in the reading log; the section no longer says "a diffusion objective alone"); NLD-3B 1T, 300B, 45B tokens
  cut for length (keys `lit.nld.stage1`, `stage2`, `sft` exist); "evaluates only English benchmarks" replaced by
  nothing: the sentence "its paper reports no language other than English" was cut for length.
- #23: `design.tau` and `design.qwen.batch` used; AR passes counted on replay, sub-block definition beyond the
  original, L2R as threshold-prefix at 1.0, why only Spanish and English: not done.
- #24 (PARD sub-block scope): not done here (Section 2 or 5).
- #25 (prose): "does not belong to one model" kept only in the Models paragraph; "keep the standard one" and
  "drawn and unlabelled" rewritten; the comma at the old l.78 fixed by rewriting.

## Table and figure requests

**Table "models" (`tab-models`, generated).**
- Fill the NLD-3B row of the multi-token column: `fert.nld.es.multi` and `fert.nld.en.multi`. Drop "not measured".
- Show the same-tokenizer row as `fert.qwen.es.multi` / `fert.qwen.en.multi` with "(same tokenizer)", not a
  merged cell.
- Training column: "converted from AR" (Fast-dLLM v2), "AR; source of Fast-dLLM v2" (Qwen), "from AR; joint AR and
  diffusion" (NLD-3B), "diffusion from scratch" (LLaDA).
- Add a column "Decoders run (sections)" per model. Draft, to verify: Fast-dLLM v2: Top-k k = 1, 2, 4, 8,
  Threshold, L2R, PARD, grouping rules at k = 2 (Sections 4 to 6); Qwen: AR (5, 6); NLD-3B: AR, Top-k k = 2, 4, L2R,
  PARD, PARD after fine-tuning, MGSM in eleven languages (4, 6, 7); LLaDA: about 1 and 4 tokens per step on
  subsets (4).
- Caption: spell out NLD-3B; give the ratios `fert.qwen.ratio.multi`, `fert.nld.ratio.multi`,
  `fert.llada.ratio.multi` in one sentence ("a Spanish word is X to Y times as likely as an English word to have
  more than one token"); replace the NLD token-ratio sentence (`nld.cost.es`, 250 MGSM questions) or move it to the
  text.

**Captions elsewhere (X13).** Add "standard extractor" to the Figure 2(b) caption and to the `tab:app-bench`
caption, and make the extractor explicit in every table or figure that shows MGSM accuracy.

## For the appendix

- Appendix A: dates and commits of the two registration documents (frozen preregistration, checkpoint plan), the
  order register, pilot, metric change, main runs, an anonymized link, the approval-SHA blank, the pooling date
  (commit `167f768` vs the 2026-11-08 comment in `table37.py`: verify), and deviations 7 to 24 of Part C.2.
- Appendix B: duplicate precedence (duplicate over splice over non-word), splice versus non-word note, the skip
  list in full, what leaves the denominator (special tokens, other scripts, last word of a capped output), the
  reason for and the effect of the 28-pair exclusion, tipping-point arithmetic, recall blind spots, lexicon
  asymmetry, wordfreq version, the Xu and Cai comparison, IFEval share of pooled words.
- Appendix C: truncation per benchmark and language at k = 4 (`trunc.*`), FLORES+ first-newline cut per decoder
  (`flores.cut.*`), IFEval_es differences, the registered IFEval sensitivity.
- Appendix D: M0 discrepancy between experiments, bf16, driver, H2.
- Protocol list: prompts, chat template, revisions, sub-block cache, chrF++ signature, LLaDA steps and EOS handling.
- The IFEval example of why both cost measures exist, and the NLD-3B AR-mode extractor numbers.

## TODO keys

- `TODO.design.c2.resamples`: 4,000 (`numbers_exp1.py:113`, `N_BOOT_C2`).
- `TODO.design.t37.nolevel`: 90, the confidence level of the registered No rule (the checker rejects a literal
  "90\%"; alternatively whitelist it).
- Optional, for the appendix list: `wb.ifeval.thr.es.noexcl` (4.04), `t37.wordshare.ifeval.k{1,4}.{es,en}` (71 to
  80%), `nld.smoke.*` (n and rates of the smoke run).

## Open for the human author

- **Dates in the text.** The guide's short form has no dates; reviewers asked for dates, commits and a link. Decide
  whether they go in Appendix A only.
- **Citation for the harness.** `biderman2026lessons` is the only harness citation in `custom.bib`; the reading log
  marks it "no" for the extractor behaviour. The project's own README asks for the Zenodo record. Needs a decision
  and a new bib entry (I cannot edit `custom.bib`).
- **Where NLD-3B and the fine-tune ran.** The launch records show the second machine's user path
  (`/home/franco/...`); I did not state it. If it is correct, one clause in the machines paragraph.
- **Why Spanish and English only in Sections 4 to 6.** The newcomer review proposes "the detector needs
  dictionaries"; I could not verify that this was the reason, so the text does not say why.
- **Main model.** "Our main model" is a choice I made explicit; the reason (an AR source with the same tokenizer) is
  implied by the control sentence. Confirm.
- **Length.** The section is 45% longer than before. Either accept it, or decide which of the cuts above to restore
  elsewhere.
- **The pilot's role.** "Set the token caps and the batch size" follows 3e's rewrite; the registration also lists
  other pilot uses (MGSM cap, LLaDA EOS, AR parity). Confirm the list.
