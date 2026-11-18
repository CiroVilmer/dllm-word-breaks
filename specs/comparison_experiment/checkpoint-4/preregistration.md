# Checkpoint 4: planner vs model on the same weights (issue #27)

**Status: draft**, 2026-11-18. Written by Claude Code with Ciro; every design decision below was taken by Ciro in that session. No human has reviewed the numbers yet: they come from an exploratory analysis of the stored per-item rows (`results/planner-vs-model/existing_data.py`, output in `existing_data.txt`), not from a new run. Rationale and sources: `vault/10-research/investigations/2026-11-18-planner-vs-model-test.md` (Spanish). Predictions written before the run: `predictions.md` in this folder.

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

**L2R** = count rule `threshold-prefix` × `co-reveal` with τ = 1.0 (setting `ptau1.0-b16`). It is PARD's rule at the maximum threshold. A softmax probability is never > 1.0, so every step takes the fallback and reveals exactly one token, the leftmost masked position of the active sub-block [measured: `count.py` L302-307; `tests/unit/test_threshold_prefix.py` 10 passed; `bench.py plan` accepts the spec]. The PARD paper calls this sampler "AR" [sourced: 2607.24306 §3.1, §5.2].

- **It is not AR decoding.** Positions still see masked positions on their right inside the block. **It is not "no planner" either**: it is the planner closest to AR that these weights allow, and the ceiling any left-to-right rule can reach.
- **English prior.** The PARD paper reports for Fast-dLLM v2 7B: AR 84.3 vs PARD 83.8 on GSM8K, and 62.5 vs 62.1 on IFEval [sourced: 2607.24306 Table 1]. Its setup differs from ours: cap 2048, its own prompts, batch not stated.
- **Settings identical to checkpoint 3:** bf16, greedy, block 32, sub-block 8, block cache, engine `batched`, batch 16, `finished_rows: keep`, the same `-main` datasets and caps, seed 0.
- **Pre-checks:**
  - A unit test pinning "τ = 1.0 reveals exactly one token, the leftmost, on every step".
  - On the VM, the first batch's trace must show one chosen position per decode step, with `why = forced_leftmost`.

## 3. Questions

Sign convention: positive means PARD leaves quality on the table. (#27 writes PARD − reference, the opposite sign.)

**Q1, margin in Spanish:** margin_es = score_es(L2R) − score_es(PARD τ = 0.9). How much quality PARD's parallel commits cost Spanish, with order and weights fixed. Under the hypothesis that L2R is the ceiling of left-to-right rules, it also bounds what a better rule of that family (#26) can recover.

**Q2, Spanish-specific part:** interaction = margin_es − margin_en. This is the planner share of the Spanish excess deficit.

**Reported, not tested:**
- **The decomposition** G(PARD) = interaction + G(L2R). G(L2R) is the "model" part: weights, diffusion objective and mask context together, which this design cannot separate. Also reported: the share interaction / G(PARD) with its interval.
- **The order × parallelism square** (section 1), per language.
- **The share of items whose L2R and PARD outputs are token-identical.**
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
| FLORES+ | 962 | corpus chrF++ (output language es or en; the input is the other one) | 128 | **Decides** whether an effect exists (Q1, Q2) |
| IFEval | 491 | prompt-level strict | 1280 | **Bounds** the accuracy effect (estimate and 95% CI; the upper bound is the reading) |
| MGSM | 200 | exact match | 512 | Descriptive, and bound (too few items to decide) |
| MGSM + IFEval pooled | 691 | as above, resampled within benchmark | — | Pooled bound in accuracy |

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
- **Why MGSM cannot decide.** Two decodings of the same items already disagree on about 50 of the 200 Spanish MGSM items. Even the same planner at batch 1 vs batch 16 changes correctness on 24.5% of Spanish and 12.8% of English items [measured: checkpoint 0 pilot, n = 49 and 47].
- **What the accuracy benchmarks can do.** Only FLORES+ can see effects of about 2 pp's size. IFEval detects about 4 pp or more, and MGSM about 9 pp or more. Below that they bound the effect; they do not detect it.
- **FLORES+ caveat.** Its es and en rows also differ in input language and reference [spec-final §17].

## 5. Thresholds, labels and tests

| Outcome | Relevance threshold | Equivalence margin δ |
|---|---|---|
| Accuracy (IFEval, MGSM) | 2 pp | 5 pp |
| FLORES+ | 1 chrF++ | 1 chrF++ |
| Word breaks per 100 words | none (size reported) | 0.25 |

- **The thresholds and margins.**
  - 2 pp is the professor's minimum effect of interest.
  - 5 pp is experiment 1's margin. Accuracy labels are printed but do not decide (section 4). With IFEval's SE of about 1.4 pp, "below δ" needs an estimate within ±2.7 pp.
  - 1 chrF++ is about half of the Spanish excess deficit on FLORES+ (2.1 at k = 1).
  - 0.25 breaks per 100 words is about PARD's whole excess over Qwen (0.16 on MGSM, 0.24 on IFEval; table 39).
- **Labels**, computed and printed for every benchmark and question; only the FLORES+ ones decide:
  - **relevant:** the lower bound of the 95% CI exceeds the threshold. This is a one-sided test of H0: effect ≤ threshold at 2.5%; the bootstrap p-value is computed on (replicate − threshold).
  - **present:** the 95% CI excludes 0 on the predicted side, but the result is not relevant.
  - **below δ:** the 90% CI lies inside (−δ, +δ). It reads "no effect of size δ or more", never "no effect".
  - **reverse:** the 95% CI excludes 0 on the other side.
  - **inconclusive:** anything else.
- **Precedence:** effect-first (`decide(precedence="effect-first")`). A significant effect smaller than δ counts as present.
- **Both labels are printed.** Next to each effect-first label, the label of experiment 1's rule (no-first, `decide()` default), so that "No (effect below δ)" stays visible. The decision uses the effect-first label.
- **Test:** paired percentile bootstrap over items with `analysis/contrasts.py`. 10,000 resamples, seed 0. The es and en versions of an item are drawn together. FLORES+ corpus chrF++ is recomputed on every resample.
- **Multiplicity.**
  - Existence is decided on one benchmark (FLORES+), so there is no correction across benchmarks for Q1 and Q2. Q1 and Q2 are separate families, as in experiment 1.
  - Word breaks are decided on FLORES+ only, like Q1 and Q2. There δ = 0.25 is reachable: SE ≈ 0.05, 90% half-width ≈ 0.09. On IFEval the 90% half-width is ≈ 0.38, so "below δ" is impossible. On MGSM, PARD's Spanish rate is 0.21, so "below δ" is close to automatic. MGSM and IFEval word breaks are therefore descriptive.
  - The accuracy bounds are estimates, not tests.
- **IFEval exclusion.** Word breaks on IFEval leave out the 28 pairs whose response-language instruction differs between es and en, as in the reports. Scores use all 491 pairs, with a sensitivity row without those pairs [spec-final §17].
- **Deviations from experiment 1's conventions** (spec-final `preregistration.md`, `decisions/02-metrics.md` §3), fixed here before any data:
  - δ in chrF++: 1 instead of 2.
  - δ in word breaks: 0.25 instead of 1 per 100 words.
  - Precedence: effect-first instead of no-first (both printed).
  - New relevance thresholds: 2 pp and 1 chrF++.
  - One deciding benchmark, instead of Holm over model × benchmark.

## 6. What each result decides

Keyed on the FLORES+ labels. The accuracy bounds size the stakes in every row.

| FLORES+ Q1 | FLORES+ Q2 | Reading | Direction |
|---|---|---|---|
| relevant or present | relevant or present | Parallel commits cost Spanish more than English, with weights and order fixed | Planner work aimed at Spanish (#26). Expected accuracy gain at most the IFEval/MGSM upper bounds. Section 8 says which kind of rule |
| relevant or present | below δ | PARD leaves quality in both languages; no Spanish-specific cost | Planner work helps both languages but does not close the Spanish gap |
| below δ | below δ | PARD is within 1 chrF++ of the left-to-right ceiling. The Spanish excess deficit sits in the model | Model side: continuations in section 11 |
| any other combination | | Not decided | Report estimates and bounds; no change of direction on this result |

- **Extra row, Spanish text quality:** if the FLORES+ word-break margin in Spanish (breaks(PARD) − breaks(L2R)) is present, the planner affects Spanish text quality even where scores do not move. A rule with PARD's speed and L2R's break rate becomes a candidate target, subject to the metric's validation.
- **The professor's two branches.** "No planner effect, it is all the model" corresponds to row 3. "The planner matters" is already true at fixed weights for the general effect (section 1). This checkpoint asks whether it matters for the Spanish gap at PARD's operating point.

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
  - Otherwise PARD is rerun in the IFEval job, so that every contrast that decides comes from one run.
  - Either way, replicate − checkpoint 3 is reported as the negative control (expected: below δ).
- **Why we expect a match** [hypothesis]: decoding code, lockfile, GPU model and driver are the same across the checkpoint 1 and 3 VMs [measured: `git diff`, `launch-env.txt`]. Checkpoint 1 ran from a dirty tree.
- **Cost:** about 5.1 L4-hours, or about 7.0 with the rerun, including ~150 s per model load. Taken from measured cell times [measured: `checkpoint-1/COST.md`, `checkpoint-3/COST.md`]; L2R is assumed to cost like k = 1 [hypothesis]. Budget so far: 50.25 of about 270 L4-hours.
- **Not run:** k = 1 and threshold replicates (the square is descriptive), MMLU-ProX, more items.

## 8. Mechanism analysis

Preregistered here; the code is written after the run, since it does not touch the GPU jobs. **Status: under discussion with Ciro.**

**Primary: the first divergence.** For each item, find the first generated token where L2R and PARD differ.
- **The argument.** With the same weights and greedy decoding, a token PARD reveals as the leftmost of its step sees the same context L2R would. Only a token PARD revealed together with its left neighbour was predicted without seeing that neighbour [hypothesis: assumes identical cache states; batch dynamics also differ between the two planners, which the analysis must check on the traces].
- **Classification:**
  1. **Not co-revealed:** PARD revealed that position as the leftmost of its step. Numerics or batch, not the planner.
  2. **Co-revealed**, by token type: word-internal letter piece, digit, word start, punctuation or other.
- **Fertility predicts:** in Spanish, word-internal co-revealed pieces are over-represented among first divergences, relative to their share of all co-revealed tokens, and more than in English.
- **Fragility predicts** (Spanish is less confident, so any co-reveal hurts more): similar type shares in both languages once the token's confidence is controlled; what differs is how many items diverge.

**Secondary: item-level regression.** score(L2R) − score(PARD) per item on two counts from PARD's trace: same-word co-revealed piece pairs and all co-revealed tokens.

**Interpretation.** Read as a mechanism only if FLORES+ shows an effect (section 6). Otherwise it describes how PARD and L2R differ, with no causal claim.

**Known facts for the reader** [measured]:
- PARD reveals 1.76 tokens per content forward in Spanish vs 2.24 in English on MGSM, and 1.39 vs 1.37 on IFEval (`tpf_content`, checkpoint 3).
- 33.4% of Spanish words vs 5.9% of English words are multi-token with the Qwen2.5 tokenizer (table 35).

## 9. Predictions

Written before any run: `predictions.md`. Synthesis of three agent forecasters, reviewed and confirmed by Ciro:
- MGSM L2R: 66 in Spanish and 81 in English.
- Spanish margin: about +2 pp on IFEval and +0.9 chrF++ on FLORES+.
- Small positive interaction.

Under the rule in section 6 and the same-run SEs (section 4), the derived label probabilities on FLORES+ are about 75% present (36% of them relevant) for Q1 and 61% present for Q2, confirmed by Ciro. These are the only predictions on record: the team decided not to add its own (Ciro, 2026-11-18).

## 10. Execution

**Checkpoint 4 of the existing worker** (`specs/comparison_experiment/worker/`). It reuses the launcher, `job.sh`, the cost and run logs, the approval gate, and the "same flow" rules (specs copied from checkpoint 1, both languages in one file, never `--limit`, `bench.py plan` before any GPU job). Expected VM: Franco's, where checkpoint 3 ran.

**The worker** runs the cells in order, scores (`broken_words@2` included), writes the rows and the replicate comparison, and writes RESULT.md and COST.md descriptively. It assigns no labels: the humans run the analysis script of section 5 afterwards, as with the checkpoint 2 and 3 contrasts.

**Before launch** (code on a branch, one PR, because it touches a shared contract):
1. This document and `predictions.md` merged.
2. A "Checkpoint 4" section and a budget row in `worker/prompt-final.md`, with a cap of 20 L4-hours (Ciro, 2026-11-18). The projection is 5.1 to 7.0.
3. `run.sh` and `job.sh` accept checkpoint 4.
4. A replicate mode in `scripts/batch_agreement.py` (`--replicate`, labelled `comparison: "replicate"`, never check d), with tests.
5. The unit test of section 2.
6. The analysis script of sections 3 to 6, `scripts/checkpoint4.py`, with tests.
7. `HUMAN_APPROVED` in `results/comparison-final/checkpoint-3/`, given by Ciro on 2026-11-18.
8. Human approval of the launch.

Items 2 to 7 are done in the PR that adds checkpoint 4. Item 8 is pending.

**Figures**, fixed now and rendered by the humans after the run with `results/comparison-final/checkpoint-4/plots/make_plots.py` (written after the run, like the renderers of checkpoints 1 to 3):
1. **Decision (forest plot).** Q1 and Q2 per benchmark, each with its 95% CI, the relevance threshold marked and the ±δ band shaded. FLORES+ is highlighted as the deciding benchmark. One panel per unit: pp, chrF++ and word breaks per 100 words.
2. **Model vs planner.** Per benchmark, the Spanish excess deficit vs Qwen, G(PARD), split into the planner part (the interaction) and the model part, G(L2R), with intervals.
3. **Order × parallelism square.** Scores of k = 1, threshold τ = 0.9, PARD and L2R, Spanish and English, as an interaction plot: one token per step vs adaptive on x, one line per order (confidence, left to right).
4. **Updated frontier** (plot 33 of checkpoint 3): score against forwards per token, with L2R, and PARD on FLORES+, added.
5. **Mechanism**, only with section 8: the token type at the first divergence, Spanish vs English.

## 11. Limitations and continuations

**Limitations:**
- G(L2R) mixes weights, diffusion objective and mask context.
- Existence is decided on translation. Accuracy effects are only bounded.
- One seed and greedy decoding: the CIs cover item sampling, not run-to-run numerics (the replicate measures those).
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
- the first-divergence argument.

A parallel draft by Franco (`fs/docs-planner-broken-words-spec`, v1 `b55e1e0`) was compared with this one on 2026-11-18 by a subagent. Ciro adopted six of its points:
1. Same-run power proxies.
2. Word breaks decided on FLORES+.
3. Output length and truncation.
4. The scope statement on #27's per-step table.
5. Both labels printed, with the deviations listed.
6. The `paired.csv` statement.

Not adopted: its PARD τ sweep, its fixed-leftmost-k rule and its GLMM robustness check. Its mechanism analysis (breaks when pieces of a word are co-revealed, with a τ dose-response) is still under discussion against section 8.
