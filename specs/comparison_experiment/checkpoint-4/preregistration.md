# Checkpoint 4: planner vs model on the same weights (issue #27)

**Status: draft**, 2026-11-18. Written by Claude Code with Ciro; every design decision below was taken by Ciro in that session. No human has reviewed the numbers yet: they come from an exploratory analysis of the stored per-item rows (`results/planner-vs-model/existing_data.py`, output in `existing_data.txt`), not from a new run. Rationale and sources: `vault/10-research/investigations/2026-11-18-planner-vs-model-test.md` (Spanish). Predictions written before the run: `predictions.md` in this folder.

**Revised 2026-11-20**, before any run, after an independent audit: section 13 lists what changed and what did not. Section 6 no longer maps a result to a direction.

Labels follow `AGENTS.md`: [measured] by us, [sourced] from a paper section we read, [hypothesis] otherwise.

## 1. Why this experiment

Against Qwen2.5-7B-Instruct (AR), Fast-dLLM v2 7B with PARD loses much more in Spanish than in English. MGSM, all cells measured [measured: `checkpoint-3/tables/table39.md`]:

| | Spanish | English | en − es |
|---|---|---|---|
| Qwen2.5-7B-Instruct, AR | 75.5 | 79.0 | 3.5 |
| Fast-dLLM v2 7B, PARD τ = 0.9 | 63.5 | 83.5 | 20.0 |

That comparison changes three things at once:
- **Weights.** Fast-dLLM v2 is Qwen2.5-Instruct fine-tuned on a subset of the LLaMA-Nemotron post-training data with a block-diffusion objective [sourced: 2509.26328 §3.2, §4.1]. The dataset card states no language mix.
- **Decoding.** Parallel reveals in an order the planner picks.
- **Mask context.** Inside a block every position attends to the still-masked positions on its right [sourced: 2509.26328 §3.3, App. A.2].

The paper's matched AR control, Qwen2.5-7B-Nemo-FT, appears only as a row of its Table 1 [sourced: 2509.26328 Table 1]. Hugging Face lists no such checkpoint [measured: HF API search, 2026-11-18]. #27's idea: keep the weights fixed and decode as close to AR as this model allows.

**What the stored data already shows** [measured: `existing_data.txt`; paired bootstrap over items, 10,000 resamples, seed 0]:
- **The planner changes quality at fixed weights.** Same run (checkpoint 1): k = 1 (confidence order) minus threshold τ = 0.9 on MGSM is +9.5 pp in Spanish [3.0, 16.0] (McNemar p = 0.005). PARD minus threshold is +11.5 pp in Spanish [3.5, 19.5] and +10.5 in English [5.0, 16.5].
- **Most of the Spanish excess deficit is already there at one token per step.** Define G(X) = (en − es)_X − (en − es)_Qwen. On MGSM + IFEval pooled (691 pairs), G(k = 1) = +7.8 pp [2.8, 12.7] and G(PARD) = +8.8 pp [3.9, 13.8].
- **More parallel reveal costs Spanish more, at least in translation.** The es − en interaction on FLORES+ is −0.42 chrF++ [−0.64, −0.20] for τ = 0.9 vs k = 1, and −6.2 [−7.4, −5.1] for k = 4 vs k = 1 (mean sentence chrF++). In corpus chrF++, the τ = 0.9 vs k = 1 interaction is −0.46 [−0.76, −0.21].

**What it cannot show.** The k = 1 cell reveals one token per step, but in confidence order inside the sub-block. So the remaining deficit could come from order (planner) or from the weights (model). One corner of the order × parallelism square is missing:

| | One token per step | Adaptive, τ = 0.9 |
|---|---|---|
| Confidence order | k = 1 (checkpoint 1) | threshold (checkpoint 1) |
| Left to right | **L2R: this checkpoint** | PARD (checkpoint 3) |

## 2. The reference: L2R

**L2R** = count rule `threshold-prefix` × `co-reveal` with τ = 1.0 (setting `ptau1.0-b16`). It is PARD's rule at the maximum threshold. A softmax probability is never > 1.0, so every step takes the fallback and reveals exactly one token, the leftmost masked position of the active sub-block [measured: `count.py` L302-307; `tests/unit/test_threshold_prefix.py` 10 passed; `bench.py plan` accepts the spec]. The PARD paper's "AR" sampler does the same: it always unmasks the leftmost masked position [sourced: 2607.24306 §3.1 p. 3, §5.2 p. 8]. The paper does not run τ = 1.0; that the two are the same decoder follows from its rule (strict `>`, leftmost fallback) [sourced: 2607.24306 §4 p. 5].

- **It is not AR decoding.** Positions still see masked positions on their right inside the block. **It is not "no planner" either**: it is the planner closest to AR that these weights allow.
- **It is a reference, not a proven ceiling** [hypothesis]. We expect no left-to-right prefix rule to beat it by much. The evidence is partial:
  - The PARD paper says pure AR is the best sampler on average over its benchmarks, not on each one [sourced: 2607.24306 §5.2 p. 8]. In its Table 1, PARD is above AR on MBPP Base for Fast-dLLM v2 (69.6 vs 69.3) and on HumanEval for SDAR (81.1 vs 79.3) [sourced: 2607.24306 Table 1 p. 7]. Those are single greedy runs without intervals [sourced: 2607.24306 App. C.3 p. 13].
  - Rules that revise a committed token are outside the family this reference bounds [sourced: 2611.20693 Limitations p. 8].
  - No paper we found measures it in Spanish.
- **English prior.**
  - The PARD paper reports for Fast-dLLM v2 7B: AR 84.3 vs PARD 83.8 on GSM8K, and 62.5 vs 62.1 on IFEval [sourced: 2607.24306 Table 1 p. 7]. Its setup differs from ours: cap 2048, its own prompts, batch not stated.
  - Makarov et al. report for Fast-dLLM v2 7B on GSM8K, with a 128-token window instead of our sub-block of 8: left to right 86.6, frontier-only (PARD's rule) 85.4, confidence order 82.0 at one token per step and 79.4 at several [sourced: 2611.20693 Table 2 p. 6]. They note that the effects are large mainly with windows wider than the training block [sourced: 2611.20693 Limitations p. 8].
  - Both put the English margin at about +0.5 to +1.2 points.
- **Settings identical to checkpoint 3:** bf16, greedy, block 32, sub-block 8, block cache, engine `batched`, batch 16, `finished_rows: keep`, the same `-main` datasets and caps, seed 0.
- **Pre-checks:**
  - A unit test pinning "τ = 1.0 reveals exactly one token, the leftmost, on every step".
  - On the VM, the first batch's trace must show one chosen position per decode step, with `why = forced_leftmost`.

## 3. Questions

Sign convention: positive means PARD leaves quality on the table. (#27 writes PARD − reference, the opposite sign.)

**Q1, margin in Spanish:** margin_es = score_es(L2R) − score_es(PARD τ = 0.9). How much quality PARD's parallel commits cost Spanish, with order and weights fixed. Under the hypothesis that L2R is the ceiling of left-to-right rules, it also bounds what a better rule of that family (#26) can recover.

**Q2, Spanish-specific part:** interaction = margin_es − margin_en. This is the part of the Spanish excess deficit that goes away when PARD's parallel commits are removed.
- **It is a difference between two languages, not a measure of fertility.** Spanish and English also differ in training data, in the benchmark's translation and in baseline score. This checkpoint tests no claim about tokens per word: the mechanism analysis (section 8) is exploratory.
- **It depends on the scale.** The baselines differ (MGSM: 63.5 vs 83.5), so an interaction in pp can change sign in log-odds. In the stored data, PARD minus threshold on MGSM is +1.0 pp and −0.15 log-odds, neither significant [measured: `results/planner-vs-model/audit_recompute.txt`, section 4]. Q2 on accuracy is also reported in log-odds (section 5).

**Reported, not tested:**
- **The decomposition** G(PARD) = interaction + G(L2R). G(L2R) is what remains relative to L2R: weights, diffusion objective and mask context together, which this design cannot separate. It is "the model part" only under the hypothesis of section 2. Also reported: the share interaction / G(PARD) with its interval.
- **The order × parallelism square** (section 1), per language.
- **The dose:** per benchmark and language, tokens per forward of PARD and of L2R, and the share of pairs whose two outputs have the same score statistics and length. Identical tokens imply both, so that share bounds the token-identical share from above. Token identity itself needs the run directories and belongs to section 8.
- **Output length per cell and language:** generated tokens, output words, and the share of items that hit the cap. Score and word-break contrasts are read next to these, because word breaks are counted per word and IFEval outputs reach the cap.

**Secondary, Spanish text quality:** word breaks per 100 words (`broken_words@2`, detector det2, Zipf τ 1.5, IFEval response-language exclusion as in the reports), with the same two contrasts. For word breaks the margin is breaks(PARD) − breaks(L2R), so a positive value still means PARD is worse.
- Language fidelity (`language_fidelity@1`): descriptive.
- Grammar (`grammar@1`): optional, exploratory.
- The word-break metric has no human validation yet (table 36 pending). Until it has, it cannot decide anything on its own. Every word-break number carries the label "metric unvalidated".

**Out of scope: #27's full per-step table.** #27 asks to save, for every step and every masked position of the block, the predicted token, its confidence and the committed token. The trace v0 already records, per step, the active sub-block's candidates with `conf`, `entropy`, `top_ids` / `top_p`, the chosen positions and the committed tokens (`trace/schema.py`, `StepRow`). This checkpoint keeps that trace unchanged. Extending it to all 32 positions of the block is a trace-schema change that belongs to the design of #26.

**Bench output not used: `paired.csv`.** The bench pairs each cell with its group's one-token-per-step reference. `reference_kind` (`metrics/broken_words.py`) recognizes that reference only for `threshold` with τ = 1.0, so L2R (`threshold-prefix`, τ = 1.0) comes out as `no_reference` there. Every contrast in this document comes from `items.csv` through the analysis script of section 10. `paired.csv` is not used, and `reference_kind` is not changed.

## 4. Benchmarks and their roles

| Benchmark | Pairs | Score | Cap | Role |
|---|---|---|---|---|
| FLORES+ | 962 | corpus chrF++ (output language es or en; the input is the other one) | 128 | **Tests** whether an effect exists in translation (Q1, Q2) |
| IFEval | 491 | prompt-level strict | 1280 | **Estimates** the accuracy effect (estimate and 95% CI, read against 2 pp) |
| MGSM | 200 | exact match | 512 | Descriptive, and estimate (too few items to test) |
| MGSM + IFEval pooled | 691 | as above, resampled within benchmark | — | Pooled estimate in accuracy |

**What this checkpoint cannot do.** It cannot confirm or rule out an accuracy effect of 2 to 3 pp, the size the professor named. From the paired SDs of the stored contrasts [measured: `audit_recompute.txt`, section 5]:

| | Power at 2 pp | Power at 3 pp | Pairs needed for 80% at 2 pp |
|---|---|---|---|
| MGSM, Q1 | 8 to 10% | 13 to 15% | 4,063 to 5,306 |
| IFEval, Q1 | 18 to 30% | 34 to 57% | 1,886 to 3,629 |

- The expected accuracy result is an interval that contains both 0 and 2 pp.
- No benchmark is added to fix this (Ciro, 2026-11-20: the experiments are too far along).

**FLORES+ is the benchmark where PARD acts least.** With threshold τ = 0.9 (PARD has not run on FLORES+) [measured: `audit_recompute.txt`, sections 1 and 3]:

| | Tokens per forward, es / en | Outputs with the same chrF++ statistics and length at k = 1 and τ = 0.9, es / en |
|---|---|---|
| FLORES+ | 1.18 / 1.32 | 61.4% / 79.0% |
| MGSM | 1.71 / 2.44 | not computed |

- FLORES+ outputs are about 47 (es) and 36 (en) tokens long.
- Its small standard error comes partly from this: the two decoders often give the same sentence.
- So a FLORES+ result is a result about translation. It does not carry to MGSM or IFEval, where PARD commits more tokens per step (section 6).

**Why this split.** The smallest effect each benchmark detects with 80% power (two-sided 5%, m = 1).

- **The proxy.** L2R − PARD has no data yet. The closest stored contrast is k = 1 minus threshold τ = 0.9 from one run (checkpoint 1): a one-token-per-step decoder against an adaptive one, on the same VM and code. It is computed with `analysis/contrasts.py`: FLORES+ in corpus chrF++ recomputed per resample; word breaks pooled, with the IFEval exclusion [measured: `existing_data.txt`, section "Same-run proxy"].

| | Q1 margin_es | Q2 interaction |
|---|---|---|
| MGSM | 9.0 pp | 10.6 pp |
| IFEval | 3.9 pp | 5.1 pp |
| MGSM + IFEval | 3.8 pp | 4.8 pp |
| FLORES+ | 0.35 chrF++ | 0.39 chrF++ |
| Word breaks, MGSM / IFEval / FLORES+ (per 100 words) | 0.25 / 0.65 / 0.15 | 0.25 / 0.65 / 0.15 |

- **How far to trust these numbers.**
  - They are proxies.
  - The contrasts between checkpoints (k = 1 or τ against PARD, on different VMs) gave SDEs 15-40% higher in accuracy. Read them as the pessimistic end.
  - On FLORES+, threshold τ = 0.9 reveals only 1.15 (es) and 1.29 (en) tokens per forward, against 1.7-2.4 on MGSM [measured: `cells.csv`]. PARD is likely to parallelize as little there [hypothesis]. Then FLORES+ effects understate what the same rules do on long outputs, and the proxy may understate the spread [hypothesis].

- **The expected effects are small.** Every forecast (section 9) puts the accuracy margin at about 2 pp.
- **Why MGSM cannot test it.** Two decodings of the same items already disagree on about 50 of the 200 Spanish MGSM items. Even the same planner at batch 1 vs batch 16 changes correctness on 24.5% of Spanish and 12.8% of English items [measured: checkpoint 0 pilot, n = 49 and 47].
- **What the accuracy benchmarks can do.** IFEval detects about 4 pp or more, and MGSM about 9 pp or more. Below that they give an interval; they do not detect the effect. FLORES+ detects small effects, but in chrF++ and in translation: no conversion from chrF++ to accuracy points is assumed.
- **FLORES+ caveat.** Its es and en rows also differ in input language and reference [spec-final §17].

## 5. Thresholds, labels and tests

| Outcome | Relevance threshold | Equivalence margin δ |
|---|---|---|
| Accuracy (IFEval, MGSM) | 2 pp | 5 pp |
| FLORES+ | 1 chrF++ | 1 chrF++ |
| Word breaks per 100 words | none (size reported) | 0.25 |

- **The thresholds and margins.**
  - 2 pp is the professor's minimum effect of interest.
  - 5 pp is experiment 1's margin. Accuracy labels are printed but are not tests (section 4). With IFEval's SE of about 1.4 pp, "below δ" needs an estimate within ±2.7 pp.
  - 1 chrF++ is about half of the Spanish excess deficit on FLORES+ (2.1 at k = 1).
  - 0.25 breaks per 100 words is about PARD's whole excess over Qwen (0.16 on MGSM, 0.24 on IFEval; table 39).
- **Labels**, computed and printed for every benchmark and question; only the FLORES+ ones are tests, and they feed reading 1 of section 6:
  - **relevant:** the lower bound of the 95% CI exceeds the threshold. This is a one-sided test of H0: effect ≤ threshold at 2.5%; the bootstrap p-value is computed on (replicate − threshold).
  - **present:** the 95% CI excludes 0 on the predicted side, but the result is not relevant.
  - **below δ:** the 90% CI lies inside (−δ, +δ). It reads "no effect of size δ or more", never "no effect".
  - **reverse:** the 95% CI excludes 0 on the other side.
  - **inconclusive:** anything else.
- **Precedence:** effect-first (`decide(precedence="effect-first")`). A significant effect smaller than δ counts as present.
- **Both labels are printed.** Next to each effect-first label, the label of experiment 1's rule (no-first, `decide()` default), so that "No (effect below δ)" stays visible. Section 6 uses the effect-first label.
- **Against the threshold.** Every contrast with a relevance threshold T also gets a reading of its 95% CI against 0 and T (column `threshold_reading`):
  - "at least T": the CI is above T (the same as relevant).
  - "above 0, size not resolved against T": the CI is above 0 and contains T.
  - "above 0, below T": the CI lies between 0 and T.
  - "below T, 0 not excluded": the CI contains 0 and ends below T.
  - "cannot tell 0 from T": the CI contains both.
  - "below 0": the CI is below 0.
- **For accuracy, read that column, not "below δ".** δ is 5 pp and the threshold is 2 pp, so an effect of 2.5 pp can be labelled "below δ".
- **Sensitivities**, reported and not tested:
  - Q2 on the log-odds scale, on MGSM and IFEval, with whether its sign agrees with the pp estimate.
  - Q1 and Q2 on scores without the pairs that reach the token cap in any L2R or PARD row. In the stored cells the cap is reached by 5.8 to 6.1% of Spanish FLORES+ outputs against 1.7 to 1.9% in English, and on IFEval in Spanish by 17.1% at k = 1 against 10.6% with PARD [measured: `audit_recompute.txt`, section 1].
- **Test:** paired percentile bootstrap over items with `analysis/contrasts.py`. 10,000 resamples, seed 0. The es and en versions of an item are drawn together. FLORES+ corpus chrF++ is recomputed on every resample.
- **Multiplicity.**
  - Existence is tested on one benchmark (FLORES+), so there is no correction across benchmarks for Q1 and Q2. Q1 and Q2 are separate families, as in experiment 1.
  - Word breaks are tested on FLORES+ only, like Q1 and Q2. There δ = 0.25 is reachable: SE ≈ 0.05, 90% half-width ≈ 0.09. On IFEval the 90% half-width is ≈ 0.38, so "below δ" is impossible. On MGSM, PARD's Spanish rate is 0.21, so "below δ" is close to automatic. MGSM and IFEval word breaks are therefore descriptive.
  - The accuracy bounds are estimates, not tests.
- **IFEval exclusion.** Word breaks on IFEval leave out the 28 pairs whose response-language instruction differs between es and en, as in the reports. Scores use all 491 pairs, with a sensitivity row without those pairs [spec-final §17].
- **Deviations from experiment 1's conventions** (spec-final `preregistration.md`, `decisions/02-metrics.md` §3), fixed here before any data:
  - δ in chrF++: 1 instead of 2.
  - δ in word breaks: 0.25 instead of 1 per 100 words.
  - Precedence: effect-first instead of no-first (both printed).
  - New relevance thresholds: 2 pp and 1 chrF++.
  - One tested benchmark, instead of Holm over model × benchmark.

## 6. What each result says, and who decides

**No result of this checkpoint picks the direction.** The team decides it with the professor, from the four readings below. They are fixed here, before any run, so that the discussion starts from the same table whatever the numbers are. (Revised on 2026-11-20, section 13.)

**Reading 1: does the cost exist in translation?** The only tested claim. Keyed on the FLORES+ labels:

| Row | FLORES+ Q1 | FLORES+ Q2 | It says | It does not say |
|---|---|---|---|---|
| 1 | relevant | relevant or present | In translation, PARD's parallel commits cost Spanish at least 1 chrF++, and more than they cost English | The size in accuracy (reading 2) |
| 2 | relevant | below δ | In translation, they cost Spanish at least 1 chrF++; the difference between the two languages is under 1 chrF++ | The size in accuracy (reading 2) |
| 3 | present | relevant, present or below δ | A cost exists in Spanish translation; it is not shown to reach 1 chrF++ | That an effect of 2 to 3 accuracy points exists |
| 4 | below δ | below δ | In translation, PARD is within 1 chrF++ of L2R in Spanish, and the two languages differ by less than 1 chrF++ | That the MGSM or IFEval deficit sits in the model: PARD commits few tokens in parallel on FLORES+ (reading 3) |
| 5 | any other combination | | Not resolved | — |

- In row 3, Q2's own label says whether the cost is larger in Spanish.
- In row 4, "less than 1 chrF++" is about half of the Spanish excess deficit on FLORES+ (2.1 at k = 1): the planner part there is under about half, not zero.

**Reading 2: how large is it in accuracy?** Estimated, not tested. The `threshold_reading` of Q1 and Q2 on IFEval, MGSM and their pool, against 2 pp (section 5). The expected value is "cannot tell 0 from 2 pp" (section 4).

**Reading 3: how much did PARD act?** The dose table (section 3), per benchmark and language. It says how much weight reading 1 can carry: the fewer tokens PARD commits per forward on FLORES+, the less a small FLORES+ margin says about MGSM and IFEval.

**Reading 4: what share of the Spanish excess deficit is it?** The decomposition (section 3), per benchmark: interaction / G(PARD) with its interval. The rest is relative to L2R (section 2).

**Commitments, fixed now:**
- A "present" effect that is not "relevant" is never reported as evidence of an effect of 2 to 3 points.
- Row 4 is never reported as "the Spanish deficit is in the model" for MGSM or IFEval.
- "The model part" is always written as "what remains relative to L2R".

**Extra row, Spanish text quality:** if the FLORES+ word-break margin in Spanish (breaks(PARD) − breaks(L2R)) is present, the planner affects Spanish text quality even where scores do not move. A rule with PARD's speed and L2R's break rate becomes a candidate target, subject to the metric's validation.

**The professor's two branches.**
- "The planner matters" is already true at fixed weights for the general effect (section 1). This checkpoint asks whether it matters for the Spanish gap at PARD's operating point.
- "No planner effect, it is all the model" has no row. Row 4 is the closest, and it covers translation only.
- Whether the planner effect reaches his "two, three points" is the question this checkpoint cannot answer in accuracy (section 4).

## 7. Cells, controls, order and cost

| Spec (copied from `cp1-main-*` and `cp3-dllm-*`) | Cell | Status | Decode time, L4 s [hypothesis] |
|---|---|---|---|
| `cp4-dllm-mgsm` | L2R | new | ~1,863 (k = 1 measured, checkpoint 1) |
| `cp4-dllm-mgsm` | PARD τ = 0.9, replicate | new (control) | ~1,158 (PARD measured, checkpoint 3) |
| `cp4-dllm-flores` | L2R | new | ~1,752 |
| `cp4-dllm-flores` | PARD τ = 0.9 | new (missing) | ~1,400-1,750 |
| `cp4-dllm-ifeval` | L2R | new | ~11,565 |
| `cp4-dllm-ifeval` | PARD τ = 0.9, rerun | **conditional** | ~6,855 |
| reused | k = 1, threshold τ = 0.9 (checkpoint 1); PARD MGSM and IFEval, Qwen2.5-7B AR (checkpoint 3) | — | 0 |

- **Job order:** MGSM, then FLORES+, then IFEval, so that a hard stop loses the least.
- **Conditional rule, fixed now.** After the MGSM job, compare the replicate's generated tokens with checkpoint 3's PARD, item by item.
  - If all 400 items match, cross-VM runs are reproducible and checkpoint 3's IFEval PARD is used as is.
  - Otherwise PARD is rerun in the IFEval job, so that the FLORES+ and IFEval contrasts each come from one run.
  - Either way, replicate − checkpoint 3 is reported as the negative control (expected: below δ).
- **Why we expect a match** [hypothesis]: decoding code, lockfile, GPU model and driver are the same across the checkpoint 1 and 3 VMs [measured: `git diff`, `launch-env.txt`]. Checkpoint 1 ran from a dirty tree.
- **Cost:** about 5.1 L4-hours, or about 7.0 with the rerun, including ~150 s per model load. Taken from measured cell times [measured: `checkpoint-1/COST.md`, `checkpoint-3/COST.md`]; L2R is assumed to cost like k = 1 [hypothesis]. Budget so far: 50.25 of about 270 L4-hours.
- **Not run:** k = 1 and threshold replicates (the square is descriptive), MMLU-ProX, more items.

## 8. Mechanism analysis (exploratory)

**Exploratory, not preregistered (Ciro, 2026-11-20).**
- The outline below is a starting point. It can change after the run, and Franco's version (section 12) can replace it or be added.
- The code is written after the run; it does not touch the GPU jobs.
- Whatever it finds is reported as exploratory. No claim that links the interaction to tokens per word is a tested claim of this checkpoint.

**Token identity.** The share of items whose L2R and PARD outputs are token-identical is computed here, from the run directories. `scripts/batch_agreement.py` refuses two runs with different settings, so this needs its own code.

**Primary: the first divergence.** For each item, find the first generated token where L2R and PARD differ.
- **The argument.** With the same weights and greedy decoding, a token PARD reveals as the leftmost of its step sees the same context L2R would. Only a token PARD revealed together with its left neighbour was predicted without seeing that neighbour [hypothesis: assumes identical cache states; batch dynamics also differ between the two planners, which the analysis must check on the traces].
- **Classification:**
  1. **Not co-revealed:** PARD revealed that position as the leftmost of its step. Numerics or batch, not the planner.
  2. **Co-revealed**, by token type: word-internal letter piece, digit, word start, punctuation or other.
- **Fertility predicts:** in Spanish, word-internal co-revealed pieces are over-represented among first divergences, relative to their share of all co-revealed tokens, and more than in English.
- **Fragility predicts** (Spanish is less confident, so any co-reveal hurts more): similar type shares in both languages once the token's confidence is controlled; what differs is how many items diverge.

**Secondary: item-level regression.** score(L2R) − score(PARD) per item on two counts from PARD's trace: same-word co-revealed piece pairs and all co-revealed tokens.

**Interpretation.** Read as a candidate mechanism only if FLORES+ shows an effect (reading 1 of section 6, rows 1 to 3), and never as a tested one. Otherwise it describes how PARD and L2R differ, with no causal claim.

**Known facts for the reader** [measured]:
- PARD reveals 1.76 tokens per content forward in Spanish vs 2.24 in English on MGSM, and 1.39 vs 1.37 on IFEval (`tpf_content`, checkpoint 3).
- 33.4% of Spanish words vs 5.9% of English words are multi-token with the Qwen2.5 tokenizer (table 35).

## 9. Predictions

Written before any run: `predictions.md`. Synthesis of three agent forecasters, reviewed and confirmed by Ciro:
- MGSM L2R: 66 in Spanish and 81 in English.
- Spanish margin: about +2 pp on IFEval and +0.9 chrF++ on FLORES+.
- Small positive interaction.

Under the labels of section 5 and the same-run SEs (section 4), the derived label probabilities on FLORES+ are about 75% present (36% of them relevant) for Q1 and 61% present for Q2, confirmed by Ciro. These are the only predictions on record: the team decided not to add its own (Ciro, 2026-11-18). The revision of 2026-11-20 did not change the labels, so these probabilities stand. In the rows of section 6 they give at most 36% for rows 1 and 2 together, at most 38% for row 3 and at most 13% for row 4 [hypothesis: derived from `predictions.md`; upper bounds, because each row also needs a Q2 label].

## 10. Execution

**Checkpoint 4 of the existing worker** (`specs/comparison_experiment/worker/`). It reuses the launcher, `job.sh`, the cost and run logs, the approval gate, and the "same flow" rules (specs copied from checkpoint 1, both languages in one file, never `--limit`, `bench.py plan` before any GPU job). Expected VM: Franco's, where checkpoint 3 ran.

**The worker** runs the cells in order, scores (`broken_words@2` included), writes the rows and the replicate comparison, and writes RESULT.md and COST.md descriptively. It assigns no labels: the humans run the analysis script of section 5 afterwards, as with the checkpoint 2 and 3 contrasts.

**Before launch** (code on a branch, one PR, because it touches a shared contract):
1. This document and `predictions.md` merged.
2. A "Checkpoint 4" section and a budget row in `worker/prompt-final.md`, with a cap of 20 L4-hours (Ciro, 2026-11-18). The projection is 5.1 to 7.0.
3. `run.sh` and `job.sh` accept checkpoint 4.
4. A replicate mode in `scripts/batch_agreement.py` (`--replicate`, labelled `comparison: "replicate"`, never check d), with tests.
5. The unit test of section 2.
6. The analysis script of sections 3 to 6, `scripts/checkpoint4.py`, with tests. Revised on 2026-11-20 with section 6: it prints the four readings and assigns no direction.
7. `HUMAN_APPROVED` in `results/comparison-final/checkpoint-3/`, given by Ciro on 2026-11-18.
8. Human approval of the launch: given by Ciro on 2026-11-20, after reading the revision of section 13.

Items 2 to 7 are done in the PR that adds checkpoint 4.

**Figures**, fixed now and rendered by the humans after the run with `results/comparison-final/checkpoint-4/plots/make_plots.py` (written after the run, like the renderers of checkpoints 1 to 3):
1. **Readings 1 and 2 (forest plot).** Q1 and Q2 per benchmark, each with its 95% CI, the relevance threshold marked and the ±δ band shaded. FLORES+ is highlighted as the tested benchmark. One panel per unit: pp, chrF++ and word breaks per 100 words.
2. **Reading 4.** Per benchmark, the Spanish excess deficit vs Qwen, G(PARD), split into the interaction and what remains relative to L2R, G(L2R), with intervals.
3. **Order × parallelism square.** Scores of k = 1, threshold τ = 0.9, PARD and L2R, Spanish and English, as an interaction plot: one token per step vs adaptive on x, one line per order (confidence, left to right).
4. **Updated frontier** (plot 33 of checkpoint 3): score against forwards per token, with L2R, and PARD on FLORES+, added.
5. **Mechanism** (exploratory), only with section 8: the token type at the first divergence, Spanish vs English.

## 11. Limitations and continuations

**Limitations:**
- G(L2R) mixes weights, diffusion objective and mask context.
- Existence is tested on translation only, where PARD commits the fewest tokens per forward (section 4). Accuracy effects are estimated, and an effect of 2 to 3 pp can be neither confirmed nor ruled out.
- L2R is a reference, not a proven ceiling (section 2).
- Q2 compares two languages. It does not isolate tokens per word (section 3), and the mechanism analysis is exploratory (section 8).
- One seed and greedy decoding: the CIs cover item sampling, not run-to-run numerics. The replicate uses the same items and batches, so it measures reproducibility across VMs. It does not measure how much a change of batch composition moves the outputs, which in the pilot flipped correctness on 24.5% of Spanish items (section 4). The first-divergence analysis of section 8 has no such baseline.
- The MGSM contrasts take PARD from checkpoint 3 and L2R from checkpoint 4, even when the replicate differs.
- The square takes k = 1 and threshold from checkpoint 1. Their English MGSM scores (76.5 and 73.0) are well below the confidence-order scores the PARD paper reports on GSM8K (83.6 and 82.5), while our PARD (83.5) matches its 83.8 [sourced: 2607.24306 Table 1 p. 7; measured: `existing_data.txt`]. Different items, cap and prompts; not explained.
- IFEval es and en are not fully parallel.
- The word-break metric is unvalidated.

**Continuations, only if the result points to the model side:**
- Run the same weights causally (a Qwen2 loader and HF `generate`, no masks on the right) to split mask context from weights.
- Nemotron-Labs-Diffusion-8B's AR and diffusion modes on the same weights (spec-final Q2.8; gate not run, 17 GB, transformers ≥ 5).
- Train the matched control (#27's second branch). Not costed.

## 12. Not reviewed by a human

Everything above, in particular:
- the exploratory numbers;
- the SDE proxies;
- the cost projection;
- the first-divergence argument;
- the audit of section 13, its recomputation and section 6 as revised.

A parallel draft by Franco (`fs/docs-planner-broken-words-spec`, v1 `b55e1e0`) was compared with this one on 2026-11-18 by a subagent. Ciro adopted six of its points:
1. Same-run power proxies.
2. Word breaks decided on FLORES+.
3. Output length and truncation.
4. The scope statement on #27's per-step table.
5. Both labels printed, with the deviations listed.
6. The `paired.csv` statement.

Not adopted: its PARD τ sweep, its fixed-leftmost-k rule and its GLMM robustness check. Its mechanism analysis (breaks when pieces of a word are co-revealed, with a τ dose-response) was under discussion against section 8; section 8 is now exploratory, so either version can be used after the run.

## 13. Review round of 2026-11-20: independent audit

An agent session that took no part in the design audited this document, the worker section and the analysis code at `bae136d`, before any run. Full report, with evidence and literature: `vault/10-research/investigations/2026-11-20-audit-checkpoint4.md` (Spanish). Its recomputation of the stored data: `results/planner-vs-model/audit_recompute.py` and `.txt`. No human has reviewed the audit.

**Adopted by Ciro, 2026-11-20:**

| Finding | What changed here |
|---|---|
| H1. Section 6 sent a "present" effect, which only needs a CI above 0, to the same row as a "relevant" one | Section 6: "present, not relevant" has its own row |
| H2. FLORES+ decided, and it is the benchmark where PARD commits the fewest tokens per forward | Sections 4 and 6: FLORES+ tests existence in translation only; the direction is a team decision from four readings; the dose is reported |
| H3. The professor's 2 to 3 pp cannot be tested on MGSM or IFEval | Sections 4 and 6 say so; no benchmark is added |
| H4. "L2R is the ceiling" was written as a fact | Section 2: [hypothesis], with the evidence for and against |
| H5. Q2 compares languages, not fertility, and its sign can depend on the scale | Sections 3 and 5: wording, and Q2 in log-odds as a sensitivity. Section 8 is declared exploratory, so no claim about tokens per word is tested |
| H9. No tool computes token identity between L2R and PARD | Moved from section 3 to section 8; section 3 reports an upper bound from `items.csv` |
| H10. For accuracy, δ (5 pp) is above the relevance threshold (2 pp) | Section 5: the `threshold_reading` column |
| H11. The share of outputs at the token cap differs by language and by planner | Section 5: a sensitivity without those pairs |

**Not adopted by Ciro, 2026-11-20** (kept as limitations in section 11):
- **H6.** Use the checkpoint 4 replicate, not checkpoint 3, as PARD for the MGSM contrasts. Too specific.
- **H7.** A PARD replicate with shuffled batches, to measure the noise floor. More compute, too specific.
- **H8.** Rerun k = 1 and threshold on MGSM in this job, to have the square in one run. More compute.

**Section 6** was written by the auditor from H1 and H2, in answer to Ciro's question of what decides once FLORES+ does not. Ciro dropped a separate confirmation step for it (2026-11-20).

**Not changed:** the cells, their order, the cost, the thresholds, the labels, the tests and the predictions.

**Literature added:** arXiv 2611.20693 (Makarov, Xu and Kang, 2026-11-16), which measures the order × parallelism square on Fast-dLLM v2 in English (section 2).
