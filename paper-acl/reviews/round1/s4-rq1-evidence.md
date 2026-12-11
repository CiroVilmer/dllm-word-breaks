# Section 4 (RQ1): evidence check, round 1

**Summary (5 lines)**
1. All 60+ printed numbers of Section 4, Table 3 and Figure 2 match their sources (`python analysis/check.py`: 2,473 entries, 0 problems), and every number I recomputed from the per-item files reproduces.
2. Two claims are wrong: "for task scores it holds on MGSM alone" leaves out FLORES+, where Spanish loses 6.49 chrF++ more than English ([-7.71, -5.29]). "The rate is an upper bound because the numerator counts every broken word" is also wrong: by the detector's definition, every counted break is a multi-token word.
3. The registration story does not match the frozen preregistration (`spec-final/preregistration.md`). That file registered the score contrast as Q3a.1. It registered the word-break contrast per benchmark, with LLaDA in a Holm family of 5, and with a validation precondition. So "not preregistered", "no test planned" and "Only the first row was registered" all need rewording. The section should also repeat the paper's own conclusion that the label is exploratory.
4. "Each one more fragile" misses a key fact: the Spanish/English ratio per multi-token word is already 2.3 [1.6, 3.4] at k = 1, so it is not a parallelism effect. Parallelism multiplies the per-multi-token rate by about 5.6 in both languages.
5. Smaller issues: the "refute" criterion could not be reached at the realized SE. "Pays in passes instead" and "the threshold widens it" have counter-cases (MGSM accuracy, IFEval). The figure omits the k = 8 cell, and its caption says every point has bars when the k = 2 points do not.

## What I did

- Read `reviews/material/04-rq1.txt`, `03-setup.txt`, `10-appendix.txt` (via `paper.txt`), `registry-used.md`, `figures/fig2-dose.json`, `reviews/material/fig2-dose.png`, `analysis/numbers_exp1.py` (`register_table37`, `register_rates`, `register_c1`, `register_c2`, `register_llada`), `analysis/numbers_nemotron.py` (`register_word_breaks`), `analysis/figures.py::fig_dose`, `analysis/paperlib.py`.
- Sources opened: `results/comparison-final/checkpoint-1/tables/{table37,table37_descriptive,table42}.csv`, `checkpoint-1/RESULT.md`, `specs/comparison_experiment/spec-final/preregistration.md` §2.2 and §3, `spec-final/deviation-log.md`, `draft-checkpoints/worker-prompt-final.md` lines 120-142, `src/dllm_planners/metrics/broken_words_v2.py` (docstring, `classify`), `src/dllm_planners/analysis/items.py` (`out_words`, `nfe_gen`), `bib/group1-reading.md` (LLaDA).
- I recomputed the following independently from `results/cp1-main-{mgsm,flores,ifeval}/items.csv`, `results/cp1-llada-{mgsm,flores}/items.csv` and `results/nemo-a-{mgsm,flores}/items.csv`, with my own script (scratchpad, numpy, own bootstrap draws):
  - word-break rates;
  - the Table 37 contrasts;
  - the C1 score contrasts;
  - the C2 per-multi-token rates;
  - the LLaDA and NLD-3B rises;
  - forwards per word;
  - the FLORES+ chrF++ contrast (corpus chrF++ rebuilt from `chrf_stats`).
- `python analysis/check.py --report <scratchpad>` reports PASS, 0 problems.

### Recomputation against the paper

| Quantity | Paper | Recomputed (items.csv) |
|---|---|---|
| Pooled WB/100, k = 1, es / en | 2.36 / 0.14 | 2.3577 / 0.1417 |
| Pooled WB/100, k = 4, es / en | 10.57 / 0.61 | 10.5701 / 0.6065 |
| Pooled rise es / en, difference | +8.21 / +0.46, +7.75 [+6.50, +9.04], 1,625 pairs | +8.212 / +0.465, +7.748 [+6.51, +9.06] (4,000 own draws), 1,625 |
| MGSM / FLORES+ / IFEval difference | +6.26 / +7.61 / +7.82 | +6.257 / +7.610 / +7.821 (CIs within 0.07 of the paper's) |
| MGSM score k1 → k4, es / en | 61.5 → 12.0 / 76.5 → 41.5 | same |
| MGSM drop difference (es − en) | −14.5 [−25.0, −3.5] | −14.50 [−25.00, −3.50] (CI90 [−23.5, −5.5]) |
| IFEval drop difference | +2.4 [−3.9, +8.8] | +2.44 [−3.87, +8.76] (CI90 [−2.85, +7.74]) |
| **FLORES+ chrF++ drop difference (not in paper)** | — | **−6.49 [−7.71, −5.29]** (es 45.59 → 30.79, en 52.84 → 44.53; 2,000 resamples; CI90 [−7.49, −5.46]) |
| Per 100 multi-token words, k = 4, es / en, ratio | 45.79 / 20.42, 2.2 [1.7, 3.1] | 45.79 [41.74, 49.69] / 20.42 [14.94, 27.13], 2.24 [1.68, 3.06] |
| Same, threshold, ratio | 2.4 [1.6, 3.5] | 2.37 [1.64, 3.55] |
| **Same, k = 1 (not in paper)** | — | 8.13 / 3.58, **ratio 2.27 [1.64, 3.38]**; registry `c2.pooled.k1.ratio.permulti` = 2.3 [1.6, 3.4], unused |
| Multi-token share of output words, es / en | 29.0 / 4.0 | 29.0 / 4.0 at **k = 1**; **23.1 / 3.0 at k = 4** |
| Per-word ratio at k = 4 | 17.4 | 17.43 |
| LLaDA MGSM / FLORES+ difference, n | +2.02 [+1.50, +2.59], 50 / +4.30 [+3.41, +5.20], 240 | +2.02 [+1.50, +2.60] / +4.30 [+3.41, +5.21]; tokens per step 1.00 → 3.98 (MGSM), 1.00 → 3.89/3.82 (FLORES+) |
| NLD-3B k2 → k4, MGSM / FLORES+ difference | +1.44 [+1.06, +1.83] / +0.69 [+0.39, +0.99] | +1.44 [+1.06, +1.83] / +0.69 [+0.39, +0.99] |
| NLD-3B MGSM k = 4, es / en | 2.78 [2.40, 3.19] / 0.49 [0.37, 0.61] | 2.78 [2.39, 3.20] / 0.49 [0.37, 0.61] |
| Forwards per word, k1 → thr, es/en ratio | (MGSM 2.20/1.99 → 1.27/0.81) | MGSM 1.11 → 1.56; FLORES+ 1.38 → 1.57; **IFEval 1.23 → 1.17** |
| MGSM score k1 → thr (not in text, shown in Fig. 2b) | — | es 61.5 → 52.0, en 76.5 → 73.0; difference −6.0 [−13.5, +1.5] |

## Sentence-by-sentence table

Status: M = measured, S = sourced, H = hypothesis.

| # | Text (abridged) | Verdict | Evidence | Fix |
|---|---|---|---|---|
| 1 | "If independent commits inside a word are what breaks words, a decoder that commits several tokens per step should break more words in the language with more multi-token words." | OK (H, worded as a conditional) | Hypothesis. A rival story makes the same prediction: the model is simply weaker in Spanish under any parallel commit. Row 39 bears on this. | None needed. You could say in one clause that the test checks a prediction, not the mechanism. |
| 2 | "top-k ... gives both languages the same dose ...: the k most confident masked positions of the current sub-block at every step" | OK (M) | `count.py` TopK, 8-token sub-block (factsheet §2-3). Tokens per forward at k = 4: es 3.53, en 3.52 (`table42.csv`, pooled). | — |
| 3 | "The preregistered contrast is the rise ... with FDv2, Spanish minus English, pooled over the three benchmarks." | CITATION (own registration) | The frozen `spec-final/preregistration.md` (approved 2026-11-02) defines Q3a.2 as the DiD "per model and benchmark (as Q3a.1)". The family is m = 5: FDv2 × {MGSM, FLORES, IFEval} + LLaDA × {MGSM, FLORES}. "Yes" requires a Holm p < 0.05. Precondition: "the broken-word validation gate passes ...; otherwise Q3a.2 is exploratory". The single pooled contrast comes later, from `draft-checkpoints/worker-prompt-final.md:132-142`. `deviation-log.md` Part 2 is empty, and Appendix A does not list the change of scope. | "The contrast we fixed before the main runs" (not "preregistered"). Add a deviation to Appendix A: the preregistration specified per-benchmark contrasts with LLaDA in a Holm family of five, and the checkpoint plan replaced them with one pooled contrast before the main runs. |
| 4 | "within 1 [[t37.margin]] break per 100 words" | OK (M) | `table37.csv` margin = 1.0 | — |
| 5 | "A contrast whose interval stays within 1 ... of zero would refute the hypothesis." | WORDING / OVERCLAIM | The registered "No" uses the **90%** interval strictly inside (−1, +1) (worker prompt l.139; prereg §2.2). At the realized SE of 0.653 (`table37.csv`), the CI90 half-width is 1.07 > 1, so no estimate could have produced "No". `checkpoint-1/RESULT.md:21` already says "a 'No' label stays out of reach at the main n". | Name the 90% interval and state that a "No" was unreachable at this n. The test could reject zero, not establish equivalence. |
| 6 | "word breaks rise from 2.36 to 10.57 ... Spanish and from 0.14 to 0.61 in English" | OK (M) | `table42.csv` pooled k1/k4 cells; recomputed. Note: IFEval holds 73% (k = 1) and 80% (k = 4) of the pooled Spanish words, so the pooled rate is mostly IFEval. | Optional: add "pooled over the three benchmarks (ratio of sums; IFEval supplies most words)". |
| 7 | "+7.75 (95% interval [+6.50, +9.04]) over 1,625 item pairs" | OK (M) | `table37.csv` pooled row; recomputed +7.748. 1,625 = 200 + 962 + 463. | — |
| 8 | "outside the margin" | WORDING | The registered decision is two steps: "No" fails (CI90 not inside ±1), then "Yes" holds (CI95 entirely above 0) (`RESULT.md:48`). | "Its 95% interval lies above +1." |
| 9 | "each benchmark shows it on its own (Table 3)" | OK (M, descriptive) | Per-benchmark 95% intervals all start above +4.9 (`table37.csv`). | — |
| 10 | "The hypothesis survives its test." | OVERCLAIM | The paper's own Appendix A, item 2, says "by our own rule the label of the main contrast is exploratory" (no human validation; prereg Q3a.2 precondition). `table37.csv` carries label "yes" with validation "unvalidated". Section 4 says neither. | "The prediction holds (label Yes). Because the detector has no human validation, our registration makes this label exploratory (Appendix A)." |
| 11 | Table 3, FDv2 rows (rises, differences, CIs, pairs) | OK (M) | Rises derived from `table42.csv`; differences and CIs from `table37.csv`; all recomputed. | — |
| 12 | Table 3, LLaDA rows, "about one → four tokens per step" | OK (M, exploratory) | Recomputed. Measured tokens per step: 3.98 (MGSM), 3.89/3.82 (FLORES+). | — |
| 13 | Table 3, NLD-3B rows | OK (M, exploratory, pending H4) | Recomputed exactly. | — |
| 14 | Caption: "Only the first row was registered as a test; the others are descriptive." | CITATION (own registration) | Under the frozen prereg (Q3a.2, family m = 5), the three FDv2 benchmark rows and the two LLaDA rows were the registered tests. The statement is true only of the later checkpoint plan. | "In the checkpoint plan only the first row is a test; the original preregistration tested each FDv2 and LLaDA row (Appendix A)." |
| 15 | "LLaDA, a dLLM trained from scratch with another tokenizer" | OK (S + M) | `group1-reading.md`, nie2025llada: "pre-trained from scratch". Table 1: 49.1% vs 33.4% multi-token words; mask ids 126336 vs 151665. | — |
| 16 | "same sign on a quarter of the MGSM and FLORES+ items" | OK (M) | 50/200 and 240/962 pairs, seeded draw (`RESULT.md:122`). | Add "at batch 1". The FDv2 rows use B = 16 and the full item sets, so the rows are not like-for-like. |
| 17 | "(descriptive, no test planned)" | CITATION (own registration) | The prereg Q3a.2 family includes LLaDA × {MGSM, FLORES}. | "Descriptive: the checkpoint plan dropped the test that the preregistration listed." |
| 18 | "NLD at k = 4 breaks 2.78 [2.40, 3.19] ... against 0.49 [0.37, 0.61] ... on MGSM" | OK (M) | `nemotron/checkpoint-1/.../T3_word_breaks.csv`; recomputed. | — |
| 19 | "We have not run its k = 1 cell" | OK | `nemo-a-*` settings: k2, k4, ptau0.9, ptau1.0, AR only. | — |
| 20 | "lower than the 7.24 of FDv2 on the same items" | OK (M) | Same 200 pair ids, same dataset `mgsm-cot-0shot-v1-main`, prompt condition, chat template and 512 cap (checked in items.csv). | — |
| 21 | "a first sign that the model matters as well as the planner" | OVERCLAIM (mild) / WORDING | Confounded with the candidate window: NLD-3B's top-k chooses among 32 positions (no sub-block), FDv2's among 8 (Section 3, `windows.py`). Batch sizes also differ (32 vs 16), and so do tokenizers. Exposure is similar (Spanish multi-token share in the k = 4 outputs: 22.9% NLD-3B vs 23.1% FDv2, my count), which removes one confound but not the window. | "... a hypothesis that the model matters; the two decoders also differ in candidate window (32 vs 8 positions)." |
| 22 | "MGSM accuracy falls from 61.5 to 12.0 in Spanish and from 76.5 to 41.5 in English" | OK (M) | `table42.csv`. Extractor: harness `flexible-extract` (items `quality_metric`), not validated (H5). | Name the extractor here or in the Fig. 2(b) caption (Section 3 promises "each table says which one it uses"). |
| 23 | "The Spanish drop is larger by -14.5 points [-25.0, -3.5]" | WORDING (value OK) | Recomputed −14.50 [−25.00, −3.50]. "Larger by −14.5" has the wrong sign. | "The Spanish drop is 14.5 points larger (change in Spanish minus change in English: −14.5 [−25.0, −3.5])." |
| 24 | "On IFEval the two drops do not differ: +2.4 [-3.9, +8.8]" | OVERCLAIM (value OK) | The interval includes differences beyond the registered δ of 5 pp. The CI90 [−2.85, +7.74] is not inside ±5, so the registered rule gives "Inconclusive". | "On IFEval we detect no difference (+2.4 [−3.9, +8.8]); the interval does not rule out 5 points either way." |
| 25 | "These two contrasts were not preregistered." (also Appendix A, "We did not register: the score contrast between k = 1 and k = 4") | WRONG | Prereg §3 **Q3a.1** [decided: Ciro, 2026-11-01]: "DiD = (s_es(k=4) − s_es(k=1)) − (s_en(k=4) − s_en(k=1)), top-k × co-reveal, per model and benchmark (MGSM accuracy; FLORES chrF++; IFEval prompt-level strict)", δ 5 pp / 2 chrF++, Holm m = 5. The checkpoint plan made quality "a guard and descriptive" (worker prompt l.130). | "Registered as Q3a.1 in the preregistration; the checkpoint plan reduced it to a descriptive guard (Appendix A)." Add this as a deviation. |
| 26 | Heading "Task accuracy falls further in Spanish on MGSM only." | WRONG / UNSUPPORTED (omission) | FLORES+ is part of Q3a.1 and is omitted. Its chrF++ difference is −6.49 (`table42.csv` cells), paired 95% [−7.71, −5.29] (my recompute), beyond the registered 2-chrF++ margin. | Report FLORES+ beside MGSM and IFEval, e.g. "Task scores fall further in Spanish on MGSM and FLORES+, not detectably on IFEval". If chrF++ is excluded on purpose, say why. |
| 27 | "Our claim about Spanish is therefore a claim about word form; for task scores it holds on MGSM alone." | WRONG | Same evidence as row 26. | "... for task scores it holds on MGSM and FLORES+ (exploratory) and is not detected on IFEval." |
| 28 | "at k = 4 the Spanish MGSM score is 12.0" | OK (M) | `table42.csv` | — |
| 29 | "Threshold regulates itself, committing only the positions it is confident about." | WORDING | `count.py:235-259`: it reveals every candidate with confidence > τ and always the argmax. When nothing passes τ, it still commits one position. | "... commits every position whose confidence exceeds 0.9, and at least one per step." |
| 30 | "It breaks 2.53 [2.27, 2.82] ... against 0.15 [0.10, 0.21] ..., close to the rates at k = 1" | OK (M) | `table42.csv` pooled τ 0.9; recomputed 2.531 / 0.151; k = 1: 2.36 / 0.14. | Add "pooled over the three benchmarks" (scope word missing). |
| 31 | "It pays in passes instead." | OVERCLAIM | On MGSM the threshold also costs Spanish more accuracy. Spanish goes from 61.5 to 52.0 (−9.5) and English from 76.5 to 73.0 (−3.5). The difference is −6.0 [−13.5, +1.5]: not significant, but the point estimate is above the 5-pp margin, and Fig. 2(b) shows it. | "It pays mostly in passes; on MGSM its Spanish score still falls 9.5 points against 3.5 in English (difference −6.0 [−13.5, +1.5])." |
| 32 | Forward passes per word: 1.27/0.81, 1.69/1.07, 1.07/0.91 | OK (M) | `table42.csv gen_forwards_per_word`; recomputed. Definition: (decode + commit) forwards per `\p{L}+` word, prefill excluded (`items.py:414-421`). Section 3 does not say that prefill is excluded. | Optional: add "prefill excluded" in Section 3 (Cost). |
| 33 | "some difference exists even at one token per pass (2.20 against 1.99 on MGSM)" | OK (M) | `table42.csv` k1 MGSM | — |
| 34 | "the threshold widens it" | OVERCLAIM as a general statement | The es/en ratio grows on MGSM (1.11 → 1.56) and FLORES+ (1.38 → 1.57) but shrinks on IFEval (1.23 → 1.17; the difference falls from 0.34 to 0.16). | "... widens it on MGSM and FLORES+, but not on IFEval." |
| 35 | "We read the two families together as a hypothesis: under a fixed dose Spanish pays in quality, and under an adaptive rule it pays in forward passes." | OK as H, but list the exceptions | Labelled hypothesis. The exceptions are IFEval (no detected quality cost at fixed k; pass gap narrows under the threshold) and MGSM under the threshold (row 31). | Keep as hypothesis and name the exceptions. |
| 36 | "Per 100 words, Spanish breaks 17.4 times as many words as English at k = 4." | OK (M, exploratory) | 10.5701 / 0.6065 = 17.43. | Add "pooled" and the registered CI (`c2.pooled.k4.ratio.perword.ci`). |
| 37 | "29.0% of the Spanish output words have more than one token, against 4.0% of the English ones" | WORDING (scope) | These are shares of the **k = 1** outputs (`c2.share.*` source: k1-b16). At k = 4 they are 23.1% and 3.0%. The decomposition in this paragraph closes only with the k = 4 shares: 7.8 × 2.24 = 17.4. With 29.0/4.0 = 7.3 it gives 16.3. | Use the k = 4 shares (23.1 vs 3.0), or say "in the k = 1 outputs". |
| 38 | Per multi-token word: 45.79 [41.77, 49.71] vs 20.42 [14.82, 27.30], ratio 2.2 [1.7, 3.1]; threshold 2.4 [1.6, 3.5] | OK (M, exploratory) | Recomputed. These intervals use **4,000** resamples (`N_BOOT_C2`), while Section 3 says all intervals use 10,000. | State 4,000 or rerun at 10,000. |
| 39 | Heading "each one more fragile" / "a gap remains" | UNSUPPORTED reading (omission) | The same ratio exists at **k = 1**: 8.13 vs 3.58 per 100 multi-token words, ratio 2.3 [1.6, 3.4] (registered but unused). From k = 1 to k = 4 the per-multi-token rate grows ×5.6 in Spanish and ×5.7 in English. So the extra Spanish fragility is already present at one token per step. It is not something parallel commits add. | Print the k = 1 ratio. Add: "The extra fragility is already there at k = 1 (2.3 [1.6, 3.4]); parallelism multiplies both languages' per-word risk by about the same factor." |
| 40 | "This analysis is exploratory" | OK | Appendix A | — |
| 41 | "its rate is an upper bound because the numerator counts every broken word" | WRONG | Section 3 itself: "A word made of two or more tokens is a word break when ...". `broken_words_v2.py:639` scores only words with ≥ 2 text pieces, and its docstring says "Single-token words can only be duplicates". In all 16,530 FDv2 item rows, bw_non_word + bw_splice ≤ bw_broken_multi. So the numerator holds only multi-token words. The denominator also counts multi-token words the detector skips (digits, names, acronyms), so for the checked words the rate is, if anything, a lower bound. | Delete the clause, or write: "the denominator includes multi-token words the detector skips, so the rate understates the break rate among checked words". Fix the same note in `numbers_exp1.py:856`. |
| 42 | "Section 5 shows that the extra fragility disappears when decoding follows the frontier." | WORDING | L2R ratio 0.6 [0.3, 1.1], PARD 0.8 [0.5, 1.3]: both intervals include 1, so the claim is "not detected", not "disappears". Given row 39, the comparison that isolates order is k = 1 (2.3) vs L2R (0.6), both at one token per step. | "... is not detected when decoding follows the frontier (ratio 0.6 [0.3, 1.1] for L2R, against 2.3 at k = 1)." |

## Figure 2

| Check | Verdict | Evidence / fix |
|---|---|---|
| Plotted values vs registry | OK | `figures/fig2-dose.json` matches the registry (check.py PASS). x = pooled (a) or MGSM (b) tokens per forward from `table42.csv`; k = 2 x and y values are computed or come from `ksweep-k2/table37_descriptive.csv`. |
| "Bars are 95% bootstrap intervals over items" | WORDING | The k = 2 points in panel (a) have no bars: no interval is published, and `figures.py:63` draws "the point alone". The bars are per-cell bootstraps, not paired (`RESULT.md:76`). Fix: "k = 2 word-break points have no interval". |
| "(a) Word breaks rise with parallelism in Spanish and stay near zero in English" | OVERCLAIM by omission | The k = 8 cell ran (cp1 `k8-b16`). At k = 8 the pooled Spanish rate falls to 1.91, below k = 1, because about 80% of samples are repetition loops (`RESULT.md:102-109`). The figure and the paper never mention k = 8. Fix: "up to k = 4; at k = 8 outputs collapse into loops (Appendix B)", or plot k = 8 with its loop share. |
| "(b) MGSM accuracy falls in both languages and falls further in Spanish" | OK (exploratory C1) | Add the extractor ("harness extractor, not validated"). The panel's threshold diamonds also show the Spanish MGSM loss under the threshold (row 31), which the text does not mention. |
| Readability, grayscale | OK | Spanish has a solid line and filled markers; English has a dashed line and open markers, with direct labels. Distinguishable in gray. |
| Pooled scope in (a) | OK | The title says "three benchmarks". The pooled rate is mostly IFEval (73-80% of words); could be noted in the caption. |

## Claims no file supports

1. "For task scores it holds on MGSM alone" and the heading "on MGSM only". FLORES+ chrF++ shows a larger Spanish drop: −6.49 [−7.71, −5.29].
2. "These two contrasts were not preregistered" (and the matching Appendix A sentence). Prereg Q3a.1 registered them.
3. LLaDA "no test planned" and the Table 3 caption "Only the first row was registered". The prereg Q3a.2 family listed those rows.
4. "Its rate is an upper bound because the numerator counts every broken word." The detector definition and the code say the opposite.
5. "On IFEval the two drops do not differ." An interval of [−3.9, +8.8] cannot show equality.
6. "The threshold widens it" as a general statement. On IFEval the gap narrows.
7. "It pays in passes instead." On MGSM the Spanish score still falls 9.5 points against 3.5.
8. The refutation criterion as stated: at the realized SE, a "No" was unreachable.
9. "The model matters as well as the planner." The comparison is confounded by candidate window size (32 vs 8 positions).

## Not a defect, but worth a sentence

The registered contrast holds up against repetition loops. The k = 4 outputs contain many repeated words (30.4 per 100 in Spanish, 23.2 in English), and they sit in the denominator. I recomputed per 100 non-repeated words, using the counts in `table37_descriptive.csv`. Spanish rises from 2.39 to 15.19 and English from 0.14 to 0.79, a difference of about +12.2 (arithmetic only, no interval). So the dilution works against the hypothesis, and +7.75 is conservative. One sentence and the number would preempt a reviewer's question about loops.
