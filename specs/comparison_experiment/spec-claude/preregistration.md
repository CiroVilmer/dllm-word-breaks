# Preregistration: comparison experiment (issue #14)

> - **Status:** draft for human approval. It is fixed only once a human approves it and records the date below. No human has reviewed it.
> - **Approval:** approved by: ______ on: ______ (git SHA of this file at approval: ______).
> - **Frozen commit read:** `ea75b8c7b0a9411c96e9d6d0853003cb93a051b0`.
> - **Companion:** `spec.md` (design, cells, metrics), `results-schema.md` (the one results CSV), `shells.md`, `deviation-log.md`, `open-decisions.md`.
> - **Labels:** as in `spec.md`. Items marked [proposed] or [proposed: spec-writer] are defaults that a human must approve (listed in `open-decisions.md`); until then this file is not final.

## 1. What is fixed before running

For every question with a decision rule: the primary outcome and exact contrast; the results that mean yes, no, reverse and inconclusive; δ; the smallest detectable effect (SDE) and its recomputation rule; the multiplicity family; exclusions; how the pilot is used; what is exploratory. Nothing in this file may be changed after main-run data is seen, except through `deviation-log.md` Part 2.

## 2. Rules shared by every question

### 2.1 Estimation
- Resampling unit: the item (MGSM problem, MMLU-ProX question, IFEval prompt key, FLORES sentence id). For es-en contrasts, the es and en versions of one item id are resampled together.
- Paired percentile bootstrap, 10,000 resamples, seed 0 [decided: 10,000; seed proposed: spec-writer].
- Corpus-level metrics are recomputed on every resample: chrF++ from summed per-sentence statistics; IFEval instruction-level as a pooled ratio; broken-word and grammar rates as pooled ratios (100 × Σ events / Σ scored words) [decided for chrF++ and IFEval; proposed for the rates, OD-25].
- Any selection step inside an outcome (interpolation, choosing a best planner) is repeated inside every resample.
- Dream: the item's value is the mean over its two seeds; seeds are not resampled [proposed, OD-15].

### 2.2 Tests and outcome labels
- CI95 = percentile 95% CI; CI90 = percentile 90% CI.
- Bootstrap p-value (two-sided) = 2 × min(share of resampled estimates ≤ 0, share ≥ 0), floored at 1/10,000 [proposed, OD-28].
- Holm-adjusted p-values within each question's family (§6).
- For an estimate θ with stated direction "negative" (or "positive"):
  - **Yes:** Holm-adjusted p < 0.05 and θ̂ on the stated side (equivalently the Holm-level CI excludes 0 on that side).
  - **No:** CI90 ⊂ (−δ, +δ) (equivalence, two one-sided tests at 5%) [decided]. The TOST p-value (the larger of the two one-sided p-values) is also Holm-adjusted within the family [proposed, OD-61].
  - **Reverse:** Holm-adjusted p < 0.05 and θ̂ on the other side [decided].
  - **Inconclusive:** anything else.
  - **Precedence** [proposed, OD-28]: if Yes and No both hold (a detectable effect inside ±δ), the label is "No (effect below δ)" for plan decisions, and the significance is reported.
  - **"Cannot decide at this n":** a question × benchmark whose recomputed SDE exceeds δ (§4) is reported with that label and its estimate; it is never reported as "No", even if its CI90 happens to fall inside ±δ [proposed, OD-29].
- **Margins δ** [decided: Ciro, 2026-11-02]: 5 pp accuracy; 2 chrF++; 1 broken word per 100 words; 10% on forward-pass and time ratios, applied as |mean log ratio| < log 1.10 = 0.0953.

## 3. Questions with a decision rule

Notation: s = item score; BW = pooled broken words per 100 scored words; t = seconds per item at batch 1 in timing mode; NFE = forwards counted in the loop (all roles). Cell names as in `spec.md` §2.1.

### Q2.1 [decided: Ciro, 2026-11-01]
- **Primary outcome:** MMLU-ProX-Lite accuracy (lm-eval regex) and FLORES+ corpus chrF++; one primary per benchmark.
- **Contrast:** D = (dLLM − AR)_es − (dLLM − AR)_en per item, dLLM at its primary point. Pairs: `V2-t0.9` − `QW-ar@v2`; `LL-k2` − `LM-ar`; `DR-k2` − `QW-ar@dream`. FLORES: D on corpus chrF++ per resample, es = en→es, en = es→en.
- **Yes:** D < 0 (dLLM loses more in Spanish). **No:** CI90 ⊂ ±δ. **Reverse:** D > 0. **Inconclusive:** otherwise.
- **δ:** 5 pp (MMLU-ProX), 2 chrF++ (FLORES).
- **Family:** 3 pairs × 2 benchmarks, m = 6.
- **Gate (not a test):** floor [proposed, OD-33]: Spanish score of the dLLM at its primary point < 0.5 × its AR's Spanish score, or for MMLU-ProX < 15% (chance 10% + 5 pp), on that benchmark → that model does not enter E3 for that benchmark. Checked on MGSM, FLORES, IFEval as well (E3 benchmarks).
- **Descriptive (no decision):** the same D on MGSM and IFEval; language fidelity, broken words, grammar, words per item, truncation.

### Q2.2 [decided: Ciro, 2026-11-01; scope 2026-11-02]
- **Primary outcome:** per item, L = log NFE_es − log NFE_en on MGSM-0 (250 items), total NFE [proposed: total, OD-26].
- **Cells:** `V2-t0.9`; `NM-t0.9` if the Nemotron gate passes.
- **Yes:** mean L > 0 (Spanish needs more forwards). **No:** CI90 ⊂ ±0.0953. **Reverse:** mean L < 0. **Inconclusive:** otherwise.
- **δ:** 10% (log scale).
- **Family:** models, m = 2 (m = 1 if Nemotron does not run).
- **Descriptive:** the decomposition of the es/en forwards-per-item ratio into words per item × tokens per word × forwards per token; LLaDA and Dream forwards per output word es vs en.

### Q2.3 [decided: Ciro, 2026-11-01]
- **Primary outcome** [proposed, OD-35]: per item, G = log(t_dLLM / t_AR)_es − log(t_dLLM / t_AR)_en, dLLM at its primary point, AR via HF `generate`, both in timing mode at batch 1.
- **Benchmarks for the rule** [proposed, OD-34]: MGSM-0 (all items) and FLORES (all sentences). MMLU-ProX and IFEval timing subsamples are descriptive.
- **Yes:** mean G > 0 (the dLLM's relative speed is worse in Spanish, i.e. the speedup is smaller). **No:** CI90 ⊂ ±0.0953. **Reverse:** mean G < 0. **Inconclusive:** otherwise.
- **Secondary decision (same labels, own family):** per language, mean log(t_dLLM / t_AR) < 0 means "the dLLM is faster".
- **δ:** 10%. **Family:** pair × benchmark, m = 6 (8 with Nemotron).
- **Validity:** every result carries its Q2.6 label.

### Q2.4 [decided: Ciro, 2026-11-01; protocol 2026-11-02]
- **Outcome** [proposed, OD-37]: per (pair, language, batch B), R_B = log(words/s_AR / words/s_dLLM), words/s = B × forced length / wall ÷ tokens per word (Q0.1, that model and language). CI over the 10 measured batches per side (independent samples bootstrap).
- **Labels per B:** "AR faster" if CI95 > 0 and R̂_B > 0.0953; "equivalent" if CI90 ⊂ ±0.0953; "dLLM faster" if CI95 < 0 and R̂_B < −0.0953; otherwise "unresolved".
- **Result:** the crossover band (largest B labelled "dLLM faster" to smallest B labelled "AR faster" that stays so for all larger B up to OOM) and the OOM batch, per pair and language. A pair with "AR faster" at B = 1 has crossover at B = 1.
- **Spanish vs English:** descriptive: "differs" if the labels differ at any B.
- **Family:** none (descriptive across B) [proposed].

### Q2.6 [decided: Ciro, 2026-11-02] (validity gate)
- **Outcome:** kernel share K = Σ kernel durations (profiler Chrome trace) / wall time, per path and model, on 20 items per language [proposed, OD-39].
- **Rule** [bar proposed 70%, OD-40]: "passes" if the CI95 lower bound ≥ 0.70; "overhead-bound" if the CI95 upper bound < 0.70; "borderline" otherwise.
- **Consequence:** speed results of an "overhead-bound" path are labelled so; for a dLLM path, no speed claims until the loop is optimized [agent's call].

### Q2.8 [agent's call: conditional on the Nemotron GPU gate]
- **Runs only if** the Nemotron GPU smoke test passes; otherwise dropped and logged in `deviation-log.md` Part 2.
- **Contrast:** as Q2.1 with dLLM = `NM-t0.9` and AR = `NM-ar` (same weights).
- **Labels, δ:** as Q2.1. **Family:** 2 benchmarks, m = 2.

### Q2.9 [decided: Ciro, 2026-11-02]
- **Primary outcome:** per item (fixed 100-item subsample per language), I = [log(t_LL-k2 / t_LM-ar) at 8-shot − the same at 0-shot]_es − [the same]_en, timing mode, batch 1, MGSM cap 512.
- **Yes:** mean I > 0 (the ratio grows more in Spanish). **No:** CI90 ⊂ ±0.0953. **Reverse:** mean I < 0. **Inconclusive:** otherwise.
- **δ:** 10%. **Family:** one primary contrast, m = 1 [proposed, OD-62].
- **Secondary (descriptive):** the same I for `DR-k2` vs `QW-ar@dream` (same subsample) and `V2-t0.9` vs `QW-ar@v2` (all 250); MGSM accuracy 8-shot vs 0-shot per language and model.
- **Dream context overflow:** items whose 8-shot prompt + 512 exceeds 2048 tokens are excluded from Dream's Q2.9 cells in both languages and counted [proposed, OD-62].

### Q3a.1 [decided: Ciro, 2026-11-01]
- **Primary outcome:** per item, DiD = (s_es(k=4) − s_es(k=1)) − (s_en(k=4) − s_en(k=1)), `top-k` × `co-reveal`, per model and benchmark (MGSM accuracy; FLORES chrF++ corpus-level; IFEval prompt-level strict for block models). k = 4 is primary [decided via shell T3a.1].
- **Yes:** DiD < 0 (Spanish drops more). **No:** CI90 ⊂ ±δ. **Reverse:** DiD > 0. **Inconclusive:** otherwise.
- **δ:** 5 pp / 2 chrF++.
- **Family:** tier 1: Fast-dLLM v2 × {MGSM, FLORES, IFEval} + LLaDA × {MGSM, FLORES}, m = 5. Tier-2 models (Dream, Nemotron) form a separate family.
- **Secondary (no decision):** DiD at k = 2 and 8; slope of DiD on log₂ k [proposed, OD-41]; the per-word matching check (labels compared, method in `spec.md` Q3a.1, OD-42).

### Q3a.2 [decided: Ciro, 2026-11-01]
- **Primary outcome:** DiD of pooled BW: (BW_es(4) − BW_es(1)) − (BW_en(4) − BW_en(1)), per model and benchmark (as Q3a.1).
- **Yes:** DiD > 0 (broken words rise more in Spanish). **No:** CI90 ⊂ ±1. **Reverse:** DiD < 0. **Inconclusive:** otherwise.
- **δ:** 1 broken word per 100 words. **Family:** as Q3a.1, m = 5.
- **Precondition:** the broken-word validation gate passes in both languages; otherwise Q3a.2 is exploratory only for the failing language's contrast.

### Q3a.3 [decided: Ciro, 2026-11-01] (gate for E3b)
- **Outcome:** exposure E = share of Spanish multi-token words (outputs before the first stop, pooled over the model's E3b guard benchmarks) with ≥ 2 pieces committed in the same forward, at `top-k` k = 4 [definition proposed, OD-43]. Also reported at τ = 0.9 for threshold models, and the share crossing a block or sub-block edge.
- **Rule** [threshold proposed 10%, OD-44]: E3b runs for the model if Ê ≥ 0.10; does not run if CI95 upper < 0.10; otherwise a human decides.

### Q3a.4 [decided: Ciro, 2026-11-01]
- **Outcome:** at each cost level c (the Spanish forwards per output word of the model's top-k k = 2 and k = 4 cells), each planner's Spanish score interpolated linearly in log(forwards per word) between its neighbouring budget points; no extrapolation [proposed, OD-48].
- **Labels per level:** "unique best" if every Holm-adjusted test of d_j = score(top) − score(j) rejects 0; planner j "tied within δ" if CI90 of d_j ⊂ ±δ; otherwise "inconclusive" for j. Selection of the top planner is repeated in each resample.
- **δ:** 5 pp / 2 chrF++. **Family:** the comparisons d_j at one level of one model × benchmark (m = number of other planners reaching the level).

### Q3a.5 [decided: Ciro, 2026-11-01]
- **Outcome:** regret R = S_es(p*_es) − S_es(p*_en) at each cost level, both selections inside every resample (R ≥ 0).
- **Labels** [proposed, OD-49]: "carries over" if the 95th percentile of R < δ; "does not carry over" if the 5th percentile of R > 0 and R̂ ≥ δ; otherwise "inconclusive". "Reverse" does not apply.
- **δ:** 5 pp / 2 chrF++. **Family:** none (one regret per model × benchmark × level, descriptive across levels) [proposed].

### Q3b.1 [decided: Ciro, 2026-11-01]
- **Primary outcome:** Spanish, k = 4: Δ = BW(`one-per-word`) − BW(`co-reveal`), per model × benchmark (Fast-dLLM v2: MGSM, IFEval; LLaDA: MGSM, FLORES).
- **Guard** [proposed, OD-52]: on each of the model's guard benchmarks, the one-sided 95% lower bound (5th percentile) of score(`one-per-word`) − score(`co-reveal`) > −δ_score (−5 pp; −2 chrF++).
- **Yes:** Δ < 0 after Holm **and** the guard holds on every guard benchmark of that model. **Yes, guard failed:** Δ < 0 after Holm and the guard fails (not adopted). **No:** CI90 of Δ ⊂ ±1. **Reverse:** Δ > 0. **Inconclusive:** otherwise.
- **δ:** 1 per 100 words (primary); 5 pp / 2 chrF++ (guard). **Family:** m = 4.
- **Precondition:** Spanish validation gate passed.

### Q3b.2 [decided: Ciro, 2026-11-01]
- **Primary outcomes:** Spanish, k = 4, per model × benchmark: Δ_adj = BW(`one-per-word`) − BW(no-adjacent-pair); Δ_plc = BW(`one-per-word`) − BW(shifted-boundary placebo).
- **Yes (word identity matters beyond adjacency):** Δ_adj < 0 and Δ_plc < 0, both after Holm. **No (adjacency):** CI90 of Δ_adj ⊂ ±1. **No (any boundary-like constraint):** CI90 of Δ_plc ⊂ ±1. **Reverse:** Δ_adj > 0 or Δ_plc > 0 after Holm. **Inconclusive:** otherwise [proposed, OD-53].
- **δ:** 1. **Family:** model × benchmark × control, m = 8.

### Q3b.3 [decided: Ciro, 2026-11-01] (tier 2)
- **Primary outcome:** per model × benchmark: [BW_es(`one-per-word`) − BW_es(`co-reveal`)] − [BW_en(`one-per-word`) − BW_en(`co-reveal`)].
- **Yes:** < 0 (larger reduction in Spanish). **No:** CI90 ⊂ ±1. **Reverse:** > 0. **Inconclusive:** otherwise.
- **δ:** 1. **Family:** m = 4. **Precondition:** validation gate passed in both languages.

### Questions without a decision rule
- **Q0.1** (descriptive). Its flag rule: a pair whose tokens per word differ by more than 10% in either language has its per-token comparisons flagged [threshold proposed, OD-32].
- **Q2.5** (descriptive; estimated from batch-1 traces).
- **Q2.7** (scope decision; the AR-loop vs HF ratio is descriptive).
- **Q3b.4** (backlog).

## 4. Smallest detectable effect and its recomputation rule

**Formula** [proposed, OD-29]: SDE = (z₁₋₀.₀₅/(2m) + z₀.₈₀) × SD / √n (two-sided α = 0.05, power 0.80, m = Holm family size, worst case). Equivalence reach (narrower reading, [proposed]): the margin at which a true zero effect gives "No" with 80% power, (z₁₋₀.₀₅/m + z₀.₉₀) × SD / √n. Non-inferiority reach (guards): (z₁₋₀.₀₅/m + z₀.₈₀) × SD / √n, one-sided. Verdict: SDE (Holm) > δ → "cannot decide at this n".

**Provisional values before the pilot** (variance assumptions in `spec.md` §2.8, all [hypothesis]; n − 50 in brackets, for the case where the pilot is held out):

| Question × benchmark | n | SDE Holm | Equivalence reach (Holm) | δ | Verdict |
|---|---|---|---|---|---|
| Q2.1 MMLU-ProX | 588 [538] | 5.6-9.3 pp [5.8-9.7] | 5.9-9.8 pp [6.1-10.3] | 5 pp | cannot decide at this n |
| Q2.1 FLORES | 1012 [962] | 0.88-1.64 [0.90-1.68] | 0.92-1.73 [0.95-1.78] | 2 | can decide |
| Q2.2 MGSM | 250 [200] | 4.0-8.1% [4.5-9.1%] | about the same | 10% | can decide |
| Q2.3 MGSM (all items) | 250 [200] | 6.8-14.1% [7.7-15.9%] | 7-15% | 10% | depends |
| Q2.3 FLORES (all sentences) | 1012 [962] | 3.3-6.8% [3.5-6.9%] | — | 10% | can decide |
| Q2.3, 100-item subsample | 100 | 11.0-23.2% | about 12-25% | 10% | cannot decide at this n |
| Q2.4 per batch size | 10 + 10 runs | 2.5-6.5% (CV 2-5%) | — | 10% | can decide |
| Q2.8 MMLU-ProX | 588 [538] | 4.9-8.2 pp [5.1-8.6] | 5.2-8.7 pp | 5 pp | depends [cannot at n − 50] |
| Q2.8 FLORES | 1012 [962] | 0.78-1.45 [0.80-1.49] | 0.82-1.53 | 2 | can decide |
| Q2.9 LLaDA/Llama-3 | 100 | 5.8-15.0% | 6-15% | 10% | depends |
| Q3a.1 MGSM | 250 [200] | 8.4-14.0 pp [9.4-15.7] | 8.8-14.8 pp | 5 pp | cannot decide at this n |
| Q3a.1 FLORES | 1012 [962] | 0.86-1.61 [0.88-1.65] | 0.91-1.70 | 2 | can decide |
| Q3a.1 IFEval | 541 [491] | 5.7-9.5 pp [6.0-10.0] | 6.0-10.1 pp | 5 pp | cannot decide at this n |
| Q3a.2 MGSM | 250 [200] | 0.65-1.30 [0.72-1.45] | 0.68-1.37 | 1 | depends |
| Q3a.2 IFEval | 541 [491] | 0.44-0.88 [0.46-0.93] | 0.47-0.93 | 1 | can decide |
| Q3a.2 FLORES | 1012 [962] | 0.54-1.07 [0.55-1.10] | 0.57-1.13 | 1 | depends |
| Q3a.4 MGSM | 250 [200] | 6.8-10.8 pp [7.6-12.1] | 7.2-11.4 pp | 5 pp | cannot decide at this n |
| Q3a.4 FLORES | 1012 [962] | 0.43-0.86 [0.44-0.88] | 0.45-0.91 | 2 | can decide |
| Q3a.4 IFEval | 541 [491] | 4.6-7.4 pp [4.9-7.7] | 4.9-7.8 pp | 5 pp | depends |
| Q3a.5 MGSM | 250 [200] | 5.6-8.9 pp [6.3-9.9] (m = 1) | 5.9-9.3 pp | 5 pp | cannot decide at this n |
| Q3a.5 FLORES | 1012 [962] | 0.35-0.70 [0.36-0.72] | 0.37-0.74 | 2 | can decide |
| Q3b.1 BW, MGSM / IFEval / FLORES | 250 / 541 / 1012 | 0.42-0.84 / 0.29-0.57 / 0.42-0.84 | 0.45-0.89 / 0.30-0.61 / 0.44-0.89 | 1 | can decide |
| Q3b.1 guard non-inferiority, MGSM / IFEval / FLORES | 250 / 541 / 1012 | 4.4-7.6 pp / 3.0-5.1 pp / 0.29-0.58 | — | 5 pp / 5 pp / 2 | depends / can (narrowly) / can |
| Q3b.2 BW, MGSM / IFEval / FLORES | 250 / 541 / 1012 | 0.45-0.90 / 0.31-0.61 / 0.45-0.90 | 0.48-0.96 / 0.32-0.65 / 0.48-0.95 | 1 | can decide |
| Q3b.3 BW, MGSM / IFEval / FLORES | 250 / 541 / 1012 | 0.60-1.20 / 0.41-0.81 / 0.59-1.19 | 0.63-1.26 / 0.43-0.86 / 0.63-1.25 | 1 | depends / can / depends |

**Recomputation rule (fixed now)** [proposed, OD-29]:
1. After the pilot, estimate the per-item SD of each primary contrast on the pilot items with the question's own cells (chrF++: bootstrap SE of the corpus contrast on the pilot sentences × √(n_pilot / n_main)).
2. Recompute SDE, equivalence reach and non-inferiority reach with the same formula, m and the main n.
3. Apply the verdict to the point estimate of the SD; report also the value at the upper end of the 80% CI of the SD.
4. Write the values as a dated addendum below (§4.1) and in `results/<exp>/sde.csv` before analyzing any main-run data.
5. δ is not changed.

### 4.1 Addendum: SDE after the pilot
(empty until the pilot has run)

## 5. Exclusion rules

[decided where marked; the rest proposed: spec-writer, OD-54]

1. **End of output:** every output is cut at the first end-of-text token, the same way for dLLM and AR [decided]. FLORES outputs are also cut at the first newline [decided].
2. **Truncation:** an output is truncated if it reaches the cap with no stop token (block and AR models) or has no stop token inside the canvas (full-canvas models). Truncated items **stay** in every primary analysis with the score they get; excluding them would condition on a post-treatment variable. The truncation rate is reported per cell and language. Sensitivity analysis: drop items truncated in any cell of the contrast.
3. **Extraction failures** (MGSM, MMLU-ProX): scored 0, as lm-eval does; the failure rate is reported per cell and language. Sensitivity: MGSM `strict-match`, MMLU-ProX symmetric regex (both secondary).
4. **Special tokens:** removed before word-level metrics (chat markers, EOS, padding). A mask token left in a final output marks the item "invalid"; it is excluded from every cell of that contrast and counted. A decode error (for example Dream sampling `<|mask|>`, which the harness turns into an error [sourced: `vault/50-maps/open-questions.md`]) is retried once with the same seed; a persistent failure is excluded from every cell of the contrast and counted.
5. **Last word of a truncated output:** excluded from broken-word counts (the cap may have cut it).
6. **Words not scored for broken words:** runs with no letters; tokens with digits; all-capital acronyms; capitalized words not at the start of a sentence (names); pieces that are only punctuation. (These mirror the H-001 draft preregistration's provisional exclusions.)
7. **Dream context:** an item whose prompt + cap exceeds 2048 tokens is excluded from Dream's cells in both languages and counted (checked with the tokenizer before any run).
8. **Pilot items:** excluded from main analyses if the pilot is held out (OD-10).
9. **Nothing else** is excluded. Outliers in timing are kept; p95 is reported.

## 6. Multiplicity

- One primary outcome per question [decided]; Holm within each question's family (listed per question in §3) [decided: over model × benchmark].
- Families are not pooled across questions. Tier-2 models form their own family within a question.
- Secondary outcomes, descriptive benchmarks and sensitivity analyses get no multiplicity correction and carry no decision value.

## 7. How the pilot is used

[decided: the pilot measures time per generation and variance, checks Dream's context fit, and checks LLaDA and Dream quality at 2 and 4 tokens per step; the rest proposed: spec-writer, OD-12, OD-13, OD-18]

1. **Variance:** for the SDE recomputation (§4). Never to set δ.
2. **Time per generation:** to recompute the GPU-hours with `bench.py plan` and to choose budget cuts (human decision).
3. **Dream context fit:** tokenizer-only check of every item (MGSM-8 included).
4. **LLaDA and Dream at 2 and 4 tokens per step:** if MGSM accuracy at 2 tokens per step is below the Q2.1 floor in either language, the pilot stops and a human decides. Changing the primary point would be a recorded deviation.
5. **MGSM cap:** 384 if Spanish truncation at 384 stays below 1% across all pilot cells, else 512 [decided rule].
6. **LLaDA EOS suppression on FLORES:** run both settings on the pilot sentences; choose the one with the lower rate of outputs shorter than 3 words (a validity criterion, not the score); on a tie, off.
7. **E3a-2 budget calibration:** parameter values (τ, factor, EB γ, PARD k, DUS dilation) are set on the pilot items so that mean forwards per output word land near top-k k = 2, 4, 8.
8. **AR path parity:** on 10 pilot items per language, the greedy outputs of `QW-ar` and `LM-ar` through our loop are compared with HF `generate`; any difference is reported before E2.
9. **Broken-word τ_Z:** tuned on the development half of the human-labelled sheets, not on pilot outputs.
10. Pilot outputs are not used to test any hypothesis.

## 8. Exploratory only (no decision value)

- Q0.1 (descriptive, apart from its flag rule), Q2.5, the AR-loop vs HF ratio of Q2.7.
- MGSM and IFEval in Q2.1 and Q2.8; MMLU-ProX and IFEval timing subsamples in Q2.3.
- Language fidelity, grammar (LanguageTool), output words per item, truncation and parse-failure rates, everywhere.
- Broken-word subtypes; the within-run comparison of co-committed vs separately committed words; any regression on piece position or confidence.
- Q3a.1 at k = 2 and 8 and its trend; the per-word matching check (reported as "changes / does not change the label").
- The optional `LL-b32-t0.9` point; Q2.2 for LLaDA and Dream; Q2.9 secondaries.
- F2.6 roofline and arithmetic intensity; T3b.2 qualitative examples.
- Everything in tier 2 and tier 3 unless a human promotes it before its runs.
- Sensitivity analyses (§5).
- Any question × benchmark labelled "cannot decide at this n".

## 9. Deviation policy

- Any change to this file, to `spec.md` design items, or to `results-schema.md` after approval is a deviation.
- Every deviation is written in `deviation-log.md` **Part 2** before the affected analysis is run, with: date, item, change, reason, and who approved it (a human).
- A deviation decided after seeing main-run data is marked "post hoc", and the affected result is reported both ways or as exploratory.
- Dropping Q2.8 because the Nemotron gate fails, a model leaving E3 by the Q2.1 floor gate, and E3b not running by the Q3a.3 gate are pre-planned branches, not deviations, but they are also logged in Part 2 with their date.
- Pre-registration-time divergences from external protocols are in Part 1.
