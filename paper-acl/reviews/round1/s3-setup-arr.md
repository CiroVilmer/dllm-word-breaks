# ARR review: Section 3 (Experimental Setup) with Appendices A and B

**Summary (five lines).**
1. The design is careful (paired items, a held-out pilot, an AR control with the same tokenizer, a placebo arm), but Section 3 leaves out what a reader needs to reproduce the runs or to read the language contrasts: generation caps, truncation, the FLORES+ newline cut, prompts, dtype, revisions, which cells exist.
2. The registration paragraph and Appendix A disagree with the registration documents. A contrast the paper calls "not preregistered" was registered, and some registered results are missing (FLORES+ score contrast, k = 8, the checkpoint-4 interaction test).
3. The headline rests on an unvalidated detector. The main text treats the registered contrast as passed, while Appendix A says that under the authors' own rule its label is exploratory.
4. The word-break rate puts repeated words in its denominator. At k = 8 the registered contrast flips to −0.53 [−1.00, −0.03]. Over non-repeated words it is +9.0, and at k = 4 it is +12.2 (my recomputation). The paper shows neither number.
5. Machine, batch-composition and cost-metric details are missing from Section 3 or contradict each other, and RQ2 sends the reader to Section 3 for a caveat that only Appendix A contains.

Reviewer: ARR, track "Multilinguality and Language Diversity". Scope: `reviews/material/03-setup.txt` (cited below as S3 with line numbers) and Appendices A and B of `reviews/material/10-appendix.txt` (cited as App with line numbers). I read every other section for context. Recomputations marked "my check" come from the per-item files under `results/`. They are point estimates and no human has reviewed them.

---

## Scores (this section only)

| Criterion | Score | One-line reason |
|---|---|---|
| Soundness | 2.5 | The direction of the main contrast holds up under every check I ran. The magnitudes, the null claims at the frontier and the "registered test" framing are not supported as written. |
| Contribution relative to related work | 3.5 | This is the first Spanish–English word-form comparison with an AR control and a placebo intervention. The English half overlaps Xu & Cai (Fast-dLLM v2 malformed words rise with parallelism, their §4.7 per the reading log) and Makarov et al. (the order × parallelism square). |
| Experimental design | 3.0 | Good choices (pairing, pilot hold-out, same-weights anchors, placebo). Confounds that the section never states: two machines, batch composition, language-asymmetric truncation and newline cuts, a different candidate window per model. |
| Handling of limitations | 3.0 | Unusually candid for NLP (the metric is flagged in bold, and there is a deviations appendix). But the main text contradicts Appendix A on the status of the main label, and several deviations and confounds appear nowhere. |

---

## What the section does well

- Pairing every item across languages and resampling Spanish and English together is the right design for a difference of differences (S3 l.76).
- Holding out 50 pairs per benchmark as a pilot, and saying that the pilot was used to fix the metric (S3 l.51), is good practice. The git history supports the timing claim in App l.12: the metric change was committed at 2026-11-09 22:53 −0300 (`cfe52bf`), 39 minutes before the checkpoint-1 launch (`results/comparison-final/checkpoint-1/launch-env.txt`, 2026-11-10T02:32Z).
- Reporting the registered metric's result next to the revised one (+13.92 [+9.24, +18.53], App l.12) is exactly what a reader needs.
- The AR source model as a control with the same tokenizer and starting weights (S3 l.7) is a strong control, and the Qwen word-break rate (App l.42) is a useful false-alarm reference.
- The statement "every statement about word breaks in this paper is conditional on the detector" (S3 l.69) is honest and clear.

---

## Weaknesses, most damaging first

### W1. The headline claim rests on an unvalidated detector, and the main text treats the registered test as passed

**What the text says.** S3 l.68–69 says the metric has no human validation. App l.13 says the registration made the decision label conditional on validation, "so by our own rule the label of the main contrast is exploratory." The main text never says this:
- RQ1: "The hypothesis survives its test."
- Conclusion l.4: "the difference passes a registered test on three benchmarks." Only the pooled row was the test; the per-benchmark rows were descriptive (Table 3 caption).
- Abstract l.4: "contrasts registered in advance."

A reader of the main text will take the result as confirmatory. Appendix A says it is not.

**Is an unvalidated metric acceptable as the basis of the main claim?** For the *existence and sign* of the Spanish excess, I would accept it with two additions that cost no GPU time. For the *magnitudes* and for the *null claims*, I would not.

- **Existence.** Several indirect lines agree:
  - The AR model and L2R sit near zero in both languages.
  - Each benchmark shows the effect separately.
  - The intervention arms move the rate in the predicted direction, and the placebo does not.
  - A tipping-point calculation on the reported rates (my arithmetic on S3/Table 3 point estimates) shows how bad the detector would have to be. If every Spanish cell had the same precision p and English were perfect, the contrast stays above the margin of 1 for p > 0.18. In the most adversarial case (Spanish k = 1 flags all true, English k = 1 flags all false, English k = 4 all true), it stays above the margin for Spanish k = 4 precision p > 0.38.

  The authors should add this arithmetic, with the interval's lower bound in place of the point estimate.
- **Null claims.** Section 5 claims that "at the frontier a Spanish word is no more fragile than an English one" (ratio 0.6 [0.3, 1.1]). This compares rates of 0.21 (es) and 0.06 (en) per 100 words. Appendix B itself calls the AR rates of 0.17 (es) and 0.24 (en) the false-alarm level. The frontier rates sit inside that band, so the null cannot be told apart from detector noise without precision and recall at low base rates.
- **Magnitudes.** "Removes about half of the Spanish breaks", "17.4 times", "45.79 per 100 multi-token words" all depend on precision and recall per language and per cell.
- **Recall by construction.** The detector cannot see real-word errors, because only out-of-lexicon multi-token words count. Spanish inflection makes a wrong suffix that still forms a valid word (a gender, number or tense slip) more likely than in English. That would make Spanish recall lower, which is conservative for the main contrast but not for the frontier null or the per-multi-token ratios. Section 3 should say this in one sentence.

**Minimum validation I would require before acceptance.** The annotation sheets already exist (`results/comparison-final/checkpoint-0/annotation-det2/`: 100 flagged + 50 unflagged words per language, plus a second-labeller file).
1. Label the existing sheets with one native speaker per language, blind to cell. Report precision per language with Wilson intervals, split by k = 1 and k = 4: the contrast is a difference across k, so precision that depends on the dose is the bias that matters.
2. Have the second labeller label the agreement subset and report κ.
3. Add about 50 flagged words per language from L2R and PARD outputs. The current sheets come only from the pilot's k = 1, k = 4 and threshold cells, so they say nothing about the low-rate frontier cells that carry the null claims.
4. Report a miss rate from the unflagged multi-token sample. With 50 per language this is rough, and it should be called rough.
5. Two cheap CPU checks:
   - (a) Run the detector on the FLORES+ human reference translations, 1,012 sentences per language, with each tokenizer. Every flag there is a false alarm on gold text, which gives a per-language false-alarm rate.
   - (b) Inject known splices and dropped pieces into reference text and measure recall per language.
6. Restate the bars. App l.13 says the registration set bars for "precision, recall and agreement". The instructions the runs were launched under (`specs/comparison_experiment/worker/prompt-final.md` l.128–132) set precision ≥ 0.80 and κ ≥ 0.60, and say "Recall is not estimated: the sheet is not designed for it." The paper should give the bars it will actually apply.

**Change.**
- Main text: in Section 3 (Statistics), RQ1 and the Conclusion, write that the registered label is exploratory until validation, as App A item 2 already says.
- Add the tipping-point sentence to Section 3 (Word breaks).
- Drop "on three benchmarks" from Conclusion l.4.
- Either label the sheets before submission (a few hours of annotator time) or rewrite the frontier-null and per-multi-token claims as hypotheses.

### W2. The account of what was registered does not match the registration documents, and some registered results are missing

S3 l.78 and App l.5–8 say one decision contrast was registered for word form, plus the L2R–PARD contrasts. There are two governing documents:
- `specs/comparison_experiment/spec-final/preregistration.md`, approved 2026-11-02. Its approval-SHA field is still blank (l.4).
- The worker instructions `prompt-final.md`, which narrowed the scope on 2026-11-09 (commit `cfe52bf`).

Appendix A mixes them. Items 2 and 3 (validation bars including recall; "a corrected p-value over a family") come from spec-final. "One decision contrast, pooled over the three benchmarks" comes from the worker prompt. The consequences:

- **The score contrast was registered.**
  - spec-final Q3a.1 (l.115–120) registers the k = 1 → 4 score difference of differences, es minus en, on MGSM, FLORES+ and IFEval, Holm family m = 5, Yes side negative.
  - RQ1 says "These two contrasts were not preregistered", and App l.21 lists it as unregistered.
  - The FLORES+ part of it is not reported. From the paper's own App C table: (30.79 − 45.59) − (44.53 − 52.84) = **−6.49 chrF++**, beyond the registered δ of 2. That contradicts RQ1's "for task scores it holds on MGSM alone". The authors may argue that chrF++ is not comparable across target languages, but then they must say so, because the registration did include it.
- **k = 8 was a registered secondary (Q3a.1, l.120) and was run.** At k = 8 the pooled contrast is **−0.53 [−1.00, −0.03]** with label "No (effect below delta)" (`results/comparison-final/checkpoint-1/tables/ksweep-k8/table37.md`). Figure 2 and Table 3 stop at k = 4. W3 explains why the reversal is probably an artefact of the denominator, but leaving the result out invites a selective-reporting objection.
- **The grouping contrasts were registered at k = 4** (Q3b.1 and Q3b.2, l.153–174; Holm m = 4 and m = 8). The arms were moved to k = 2 on 2026-11-12 (commit `320e46c`), after the checkpoint-1 k sweep had finished. App l.21 calls the grouping contrasts unregistered without saying this. The registered-setting data exist and help the paper: at k = 4, Spanish MGSM + IFEval word breaks are co-reveal 10.51, one-per-word 3.52, random-paced 7.98 (`checkpoint-3/RESULT.md` l.1). Report them.
- **LLaDA was in the registered family** (Q3a.2, tier 1, full n). It was run on a 25% subsample (50 MGSM and 240 FLORES+ pairs) and is described as "descriptive, no test planned" (RQ1). The narrowing should be listed as a deviation.
- **The registered interaction test of checkpoint 4 is never reported.** Q2 is the margin in Spanish minus the margin in English, FLORES+ declared as a test. It came out +0.23 chrF++ [+0.10, +0.36], "present, below δ" (`results/comparison-final/checkpoint-4/analysis/tables/scores.csv`). App l.6 names it; no section reports it.
- **Status words.**
  - The checkpoint-4 document is headed "Status: draft" (revised 2026-11-20, before the runs).
  - The fine-tune document is "draft, not frozen", and both human predictions are "not written (decided … after S3 ended)" (`specs/ft_es_experiment/preregistration.md` l.3, l.106–108).
  - App l.8, "For the fine-tune we registered…", overclaims. Write "we wrote the analysis plan before the evaluation runs; it was not frozen."
- **Unlisted deviations from spec-final.**
  - Batch 16 for quality runs; spec §2.4 says batch 1 (factsheet C2).
  - The 28-pair IFEval exclusion; prereg §5.9 says "Nothing else is excluded".
  - The Zipf threshold left untuned; prereg §7.9 says it is tuned on the human labels, while the worker prompt says "Do not tune it".
  - Stratifying the bootstrap by benchmark.
  - 4,000 resamples for ten intervals (see W7).

  The project's own deviation log, Part 2, is empty (`spec-final/deviation-log.md` l.280–286).

**Change.**
- Replace S3 l.78–79 with a short "Registration" paragraph. Name the two documents with dates and commit hashes, add an anonymized link, and say in one sentence that before the main runs the scope was narrowed from N registered questions to one decision contrast.
- Turn App A into a table with one row per registered contrast: where it is reported, or why it is not.
- Reword RQ1 l.65.
- Report the FLORES+ score difference of differences, k = 8 (with W3's explanation), one-per-word at k = 4, and the checkpoint-4 interaction.
- Add the five unlisted deviations.

### W3. The word-break rate puts repeated words in its denominator; at high parallelism it falls as damage rises

S3 l.65–66 says "Repeated words are counted apart" but does not say whether they stay in the denominator. They do. Across the k sweep:
- The duplicate rate rises with k (Spanish: 1.3, 6.0, 30.4 and 84.3 duplicates per 100 words at k = 1, 2, 4, 8).
- At k = 8, 80.3% of Spanish samples are loops (`ksweep-k8/table37.md`).
- The loop share at k = 4 differs by language: 28.3% vs 16.7% (App l.33).

My check recomputed the registered contrast from `results/cp1-main-{mgsm,flores,ifeval}/items.csv` with the 28 excluded pairs removed. It reproduces 2.36, 10.57, 0.14, 0.61 and +7.75 exactly. Replacing the denominator with non-repeated words gives:

| k vs k = 1 | Registered denominator (all words) | Non-repeated words |
|---|---|---|
| 2 | +6.01 | +6.52 |
| 4 | +7.75 | +12.15 |
| 8 | −0.53 | +9.01 |

So the registered rate is conservative at k = 4, and its reversal at k = 8 comes from loops diluting the denominator, not from fewer breaks. This helps the paper, but it is a construct-validity issue the paper has to state. A rate that can fall while outputs get worse is not a monotone measure of word damage.

Two related points:
- **The pooled rate is a word-weighted ratio of sums.** IFEval supplies 71–80% of the words in every pooled cell (my check: es k = 4 → MGSM 9%, FLORES+ 11%, IFEval 80%). "Pooled over the three benchmarks" is mostly IFEval. The per-benchmark rows do protect the conclusion.
- **No per-item-mean variant.** The spec listed one as a sensitivity (factsheet §7f: not implemented).

**Change.**
- In S3 l.65–66 write: "The rate is word breaks divided by all scored letter words, repeated words included, summed over a cell's items."
- Add the non-repeated-word variant and k = 8 to Appendix B.
- Say that IFEval dominates the pooled denominator.

### W4. Section 3 omits the protocol details needed to reproduce the runs, some of which act differently by language

None of the following appears anywhere in the paper (I searched `paper.txt`). Truncation and newline-cut counts are my checks on the per-item files.

- **Generation caps:** MGSM 512, FLORES+ 128, IFEval 1,280 tokens (factsheet §2).
- **Truncation by language.** At k = 4 the share of outputs that hit the cap:

  | Benchmark | Spanish | English |
  |---|---|---|
  | MGSM | 93/200 (46.5%) | 26/200 (13.0%) |
  | FLORES+ | 287/962 (29.8%) | 190/962 (19.8%) |
  | IFEval | 390/491 (79.4%) | 298/491 (60.7%) |

  The registration (spec-final DT5, §5.2) required flagging any contrast whose truncation rates differ by 5 points or more and printing a sensitivity analysis that drops truncated items. The MGSM score contrast (−14.5) and the word-break contrast both meet that condition. Report the truncation rates and the sensitivity.
- **The FLORES+ newline cut.** Outputs are cut at the first newline before scoring (spec-final §5.1). The cut removes text from 176/962 Spanish and 58/962 English Fast-dLLM v2 L2R outputs, against 84/962 and 55/962 for Qwen. This cut is what makes a preamble line the whole scored translation, so it belongs next to the RQ3 preamble caveat and in Section 3.
- **Prompts:** lm-eval 0.4.13 `mgsm_native_cot_*` and `spanish_bench_flores_*` templates, 0-shot, chat template on (`chat` column = true in items.csv). Also dtype bf16, pinned model revisions, the Fast-dLLM v2 sub-block KV cache, and "finished rows keep".
- **LLaDA settings:**
  - One block over the whole canvas: block 512 = generation length, steps 128/512, the setting in the `cp1-llada-mgsm` items.csv.
  - EOS-confidence suppression on MGSM.
  - Linear transfer schedule, so "one or four tokens per step on average" (S3 l.42) is nominal.

  Running LLaDA-Instruct with a single block is a non-default choice and should be stated.
- **chrF++ signature.** It exists in the per-item files: `nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.6.0`. Print it.
- **IFEval_es checkers differ from the English ones.** The authors' own code notes (`src/dllm_planners/data/benchmarks.py` l.119–128):
  - Spanish words and sentences are counted with spaCy, English ones with nltk.
  - "Less than N" accepts N in Spanish only.
  - Two keys are scored against a random letter.

  Cross-language IFEval gaps therefore partly reflect the checkers. One sentence in S3 l.49 would cover it.
- **Lexicon resources.** 22 regional Spanish Hunspell dictionaries against en_US + en_GB, plus wordfreq (version, citation). The asymmetry probably makes the Spanish lexicon broader, which is conservative, but it should be stated.
- **A design matrix.** S3 l.51 says results are reported on "200 pairs of MGSM, 962 of FLORES+ and 491 of IFEval". That is not true for:
  - LLaDA (50 and 240 pairs, no IFEval);
  - the grouping arms (MGSM and IFEval only);
  - Nemotron (no IFEval; 11 languages on MGSM only);
  - the fine-tune (MGSM es/en, FLORES+ en→es).

  A table of model × planner × benchmark × n × batch × machine, in the main text or an appendix, would answer most reproduction questions at once.

### W5. Machines and batch composition: missing from Section 3 and incomplete in Appendix A

- **Broken cross-reference.** RQ2 l.77 cites "(Section 3)" for the caveat that the confidence and frontier cells ran on different machines. Section 3 never mentions machines; only App l.16 does.
- **App A item 5 is incomplete.** Two more comparisons cross machines:
  - The grouping-arm contrasts, the paper's causal intervention: the arms ran on the second VM (checkpoint 2), the co-reveal k = 2 reference on the first (checkpoint 1). The registry notes say so for every `arm.*` key.
  - The Qwen anchor rows of Table 4 (checkpoint 3) against the confidence rows (checkpoint 1).
- **Variation between runs is real and measurable.**
  - Appendix D shows 4/48 Spanish outputs identical between batch 1 and 16.
  - My check: the same weights, decoder and 200 items (Nemotron 3B, PARD τ 0.9, B = 32, Spanish MGSM) appear in two runs that differ in batch composition: mixed-language batches in `results/nemo-a-mgsm`, Spanish-only batches in `results/ft-es-c1-mgsm-es` (M0). Accuracy is 85.5 vs 83.5, correctness differs on 8 of 200 items, and only 89 of 200 items have the same output length and forward count.

  So configuration-identical reruns move accuracy by about 2 points. That is comparable to several differences the paper reads, and the bootstrap does not cover it. The paper should report this next to S3 l.77.
- **Mitigations the authors can state.**
  - Every launch used the same GPU type and driver (NVIDIA L4, 580.178.04, all four `launch-env.txt`).
  - `git diff` shows no change under `src/dllm_planners/{decoding,models,tokenization}` between the checkpoint-1 launch commit (`6276f06`) and the checkpoint 2–4 commits (my check).
  - On the pilot, the batch-1 rerun gives Spanish k = 4 at 17.58 vs 16.25 (batch 16) and English at 3.40 vs 5.51, on the all-subtype metric (`checkpoint-0/RESULT.md` l.150–155). The effect survives the batch change.
  - The placebo arm ran on the same machine as one-per-word, so one-per-word minus placebo is a contrast within one machine. Report it directly.

**Change.** Add a "Hardware and determinism" paragraph to Section 3 covering the facts above and naming the pending H2 rerun. Fix the RQ2 cross-reference.

### W6. Cost metrics have one definition in Section 3 but several in the tables

S3 l.72 defines tokens per pass as content tokens divided by "the forward passes that committed them". That matches a ratio of sums over committing forwards, which is how the Fast-dLLM v2 tables are built (`dose.csv`, `table42.csv`). The Nemotron and fine-tune tables use a mean of per-item ratios with the forwards counted up to the last content forward (registry notes on `nld.tpf.pard.*`, `ft.tpf.*`: "per-item ratio, not a ratio of sums").

Forwards per answer for Nemotron include the prefill (`nfe_total`). Forwards per word for Fast-dLLM v2 exclude it (`gen_forwards_per_word`; factsheet C3, C4). S3 l.73 also does not say which "words of the output" are counted.

"Which is the cost a reader of that language pays" (S3 l.73) is framing, not a definition. Per-word cost also ignores that the two languages use different numbers of words for the same content. For MGSM, forwards per answer (same problem) is the cleaner cost, and RQ4 already uses it.

**Change.** Give each cost metric one sentence that states the numerator, the denominator, whether prefill counts, and whether it is a ratio of sums or a mean of per-item ratios. Say which tables use which. Drop the reader-cost clause.

### W7. The Statistics paragraph overstates uniformity and misstates what the margin could do

- **Resample count.** "All intervals … with 10,000 resamples" (S3 l.76) is false for ten exploratory intervals (the `c2.*` per-word and per-multi-token rates and ratios in RQ1 and RQ2), which use 4,000 resamples per the registry. Rerun them at 10,000 or state the exception.
- **The "no effect" verdict was out of reach.** The registered rule as executed (`prompt-final.md` l.142–146) reads: "No" if the 90% interval lies inside ±1, "Yes" if the 95% interval lies above 0. At the realized standard error (0.653), the 90% half-width is 1.07, wider than the margin, so no estimate could have produced "No". The pilot-based power check had already said so: "No reach" 2.15 against a margin of 1 (`checkpoint-1/RESULT.md`, pilot table).

  RQ1 l.8, "A contrast whose interval stays within 1 break per 100 words of zero would refute the hypothesis", therefore describes an outcome the design could not deliver. Write instead: "the test would have failed had the 95% interval included zero; at this sample size it could not have shown an effect smaller than the margin."
- **Two missing details.** Corpus metrics (chrF++, pooled rates) are recomputed in every resample. The intervals carry no multiplicity correction except where stated. Both belong in S3 l.76–77.

### W8. The metric description in Section 3 is imprecise in ways that matter

- S3 l.64, "is either a non-word or a splice of pieces of two words", is circular: a non-word is defined as an unknown word that is not a splice (App l.30), so the clause adds nothing. Also, "absent from … a frequency list" is wrong. A word present in the list with Zipf below 1.5 is still flagged.

  Rewrite: *"A word of two or more tokens counts as a word break when no spelling dictionary of its language accepts it, its Zipf frequency is below 1.5, and it is not a known word of the other language. The rate does not separate splices of two words from other non-words."*
- State that "tokens" are the model's own output tokens, and that single-token words cannot be breaks by construction.
- App l.30 "a prefix and a suffix … that belong to two known words" is ambiguous. The code (`find_splice`) requires the suffix to end a known word that appears in the same output, and the prefix to start a known word.

### W9. The model table and the decoding paragraph hide a confound in model comparisons

- Table 2 gives the multi-token share for two tokenizers and "not measured" for Nemotron, then substitutes a different quantity (the MGSM token ratio). The share needs only the tokenizer (`scripts/fertility.py`), so compute it, and give the token ratio for all three tokenizers too.
- Fast-dLLM v2 chooses among the 8 positions of a sub-block; Nemotron among the 32 of a block (S3 l.40). "k = 4" is therefore not the same dose in the two models. RQ1 l.59 still reads Nemotron's lower Spanish rate at k = 4 (2.78 vs 7.24) as "a first sign that the model matters". Batch sizes also differ (16 vs 32) and outputs depend on batch size. Name both confounds wherever models are compared at equal k.

### W10. The exploratory list in Appendix A is incomplete

S3 l.79 says every unregistered analysis is marked exploratory. App l.21 does not list:
- the forwards-per-word comparison under the threshold rule (RQ1);
- the FLORES+ preamble analysis (RQ3);
- the language-ID check of the conversion data (RQ3);
- the LLaDA and Nemotron rows of Table 3 (marked descriptive in the caption, but not in App A);
- the wall-clock pilot (App D);
- the fine-tune data-size curve and the confidence-scaling diagnostic.

**Change.** Mark exploratory status where each result appears (a dagger in tables, one word in the text), and keep App A as the list of registered items only.

---

## Present only in the appendix, but needed in the main text

1. The label of the registered contrast is exploratory by the authors' own rule (App l.13). It is the status of the headline result.
2. The metric was changed after the pilot, and the registered metric gives +13.92 (App l.12): one clause in S3 l.61–69.
3. Cells ran on two machines; outputs depend on batch size (App l.16, App D). RQ2 already sends the reader to Section 3 for this.
4. AR rates as the false-alarm reference (App l.42). This reference is what lets a reader judge the frontier rates in Section 5.
5. LLaDA sample sizes (App C) and the missing IFEval runs: S3 l.51 currently states n for all models.
6. The R3 word-rule agreement in Spanish (86.7% of candidate tokens, App E). The one-per-word "intervention" enforces a predicted boundary that is wrong for about one Spanish candidate token in seven; Section 5 should say so where it describes the intervention.

Absent from the whole paper: caps, truncation rates, the newline cut, prompts, dtype, revisions, the chrF++ signature, the IFEval_es checker differences, and a design matrix (W4).

---

## Questions for the author response

1. Which document is "the registration": the spec-final preregistration of 2026-11-02 (approval SHA blank), the narrowed worker instructions of 2026-11-09, or both? Can you provide an anonymized, timestamped copy of each?
2. Why do RQ1 and Appendix A call the k = 1 → 4 score contrast unregistered, when spec-final Q3a.1 registers it for MGSM, FLORES+ and IFEval? Where is the FLORES+ part?
3. Why does Figure 2 stop at k = 4 when k = 8 was run and registered as a secondary? How do you read the pooled contrast of −0.53 [−1.00, −0.03] at k = 8?
4. Arms were moved to k = 2 on 2026-11-12, after the k sweep results existed. What motivated that, and why are the one-per-word k = 4 results (3.52 vs 10.51) not reported?
5. Can you label the existing annotation sheets before the camera-ready? If not, will you restate the frontier-null and per-multi-token claims as hypotheses?
6. Does the main contrast hold when truncated items are dropped (the registered DT5 sensitivity) and with a per-item-mean rate?
7. The fine-tune's M0 and the Nemotron PARD cell share weights, decoder, batch size and items, yet give 83.5 and 85.5 on Spanish MGSM. What differs between the two runs, and what does this imply for differences of 2 points or less read elsewhere in the paper?
8. How do the extractors handle Spanish number formatting? The custom extractor treats a comma as a thousands separator (`src/dllm_planners/scoring/extractors.py`, `_numbers`). In the standard-extractor cells I checked, I found only one Spanish output where the extracted number looks like a period thousands separator, so the effect is probably small. Please confirm.

---

## Checks I ran (for the lead; no human has reviewed them)

| Check | Source | Result |
|---|---|---|
| Recompute the registered rates and contrast | `results/cp1-main-*/items.csv`, excluded pairs from `checkpoint-1/tables/table37_excluded.csv` | 2.36 / 10.57 / 0.14 / 0.61, +7.75; k = 2 +6.01; k = 8 −0.53: all match the published tables |
| Non-repeated-word denominator | same | DiD k = 2 +6.52, k = 4 +12.15, k = 8 +9.01 |
| Benchmark share of pooled words | same | IFEval 71–80% in every k = 1 / k = 4 cell |
| Truncation at k = 4 | `truncated` column, cp1 items | listed in W4 |
| FLORES+ newline cut | `flores_newline_chars_dropped`, cp1/cp3/cp4 items | L2R es 176/962, en 58/962; Qwen es 84/962, en 55/962 |
| Same configuration in two runs | `nemo-a-mgsm` vs `ft-es-c1-mgsm-es` items | 85.5 vs 83.5; 8/200 correctness flips; 89/200 same length and forwards |
| Decoding code across launches | `git diff` 6276f06 vs 67c9159, c1f400e, 2bb1f98 | no change in decoding, models or tokenization |
| Metric-change timing | `git log -S` on prompt-final.md; checkpoint-1 launch-env | commit 22:53 −0300 on 2026-11-09; launch 02:32Z on 2026-11-10 |
| Resample counts | `registry-used.md` | 10 intervals at 4,000; the rest at 10,000 |
