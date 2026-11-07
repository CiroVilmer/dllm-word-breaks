# Preregistration: comparison experiment (issue #14)

> - **Status:** draft, fixed at the freeze commit recorded in the approval line. Approved by Ciro on 2026-11-02: decisions D1–D6 and the 23 items of `reviews/2026-11-02-proposals/01-ciro-decisions.md`. D1–D6 are the decisions in `reviews/2026-11-02-spec-claude-review.md` §1. No other human has reviewed it.
> - **Approval:** approved by: Ciro, on: 2026-11-02 (git SHA of this file at approval: ______, to be recorded at the freeze commit). The pilot GPU job is blocked until the SHA is recorded (D5).
> - **Frozen commit read:** `ea75b8c7b0a9411c96e9d6d0853003cb93a051b0`.
> - **Companion:** `spec.md` (design, cells, metrics), `results-schema.md` (the one results CSV), `shells.md`, `deviation-log.md`, `open-decisions.md`.
> - **Labels:** as in `spec.md`. Every other [proposed] item still needs approval at the freeze (H9), including the gate values (the 0.5 × floor, the 10 % exposure, the 70 % kernel share) and OD-28, OD-40, OD-49 and OD-54. The E3a-2 grid values stay open (OD-70) and must be fixed before the pilot.

## 1. What is fixed before running

For every question with a decision rule: the primary outcome and exact contrast; the results that mean yes, no, reverse and inconclusive; δ; the smallest detectable effect (SDE) and its recomputation rule; the multiplicity family; exclusions; how the pilot is used; what is exploratory. This file is frozen at approval, before the pilot; the approval line in the header records the commit SHA. Nothing in it may change after approval except through `deviation-log.md` Part 2. The pilot starts only after the approval line is filled in. The only values the pilot may set are those listed in §7.

## 2. Rules shared by every question

### 2.1 Estimation
- Resampling unit: the item (MGSM problem, MMLU-ProX question, IFEval prompt key, FLORES sentence id). For es-en contrasts, the es and en versions of one item id are resampled together.
- Paired percentile bootstrap, 10,000 resamples, seed 0 [decided: 10,000; seed proposed: spec-writer].
- Corpus-level metrics are recomputed on every resample: chrF++ from summed per-sentence statistics; IFEval instruction-level as a pooled ratio; broken-word and grammar rates as pooled ratios (100 × Σ events / Σ scored words) [decided for chrF++ and IFEval; proposed for the rates, OD-25].
- Any selection step inside an outcome (interpolation, choosing a best planner) is repeated inside every resample. Exceptions: Q3a.4 and Q3a.5 fix their planner choices once, from the full-sample estimates (D4; Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, items 7 and 8)); their interpolation is still repeated inside every resample.
- Dream: the item's value is the mean over its two seeds; seeds are not resampled [proposed, OD-15].
- Dream corpus metrics (FLORES chrF++ and the pooled broken-word rate): the per-sentence sufficient statistics of both seeds are summed before the corpus statistic is computed. Scores are not averaged across seeds, and the seeds are not resampled [proposed, OD-15].
- Dream timing: the timing runs use seed 0 only [decided, Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 10); OD-34]. In full diffusion the forwards per item are fixed by design; that one seed is enough for wall-clock time is a hypothesis.

### 2.2 Tests and outcome labels
- Intervals: CI95 = percentile 95% CI and CI90 = percentile 90% CI, both unadjusted. A displayed interval is labelled "unadjusted". A Bonferroni 95% interval (level 1 − 0.05/m) may be shown beside it; it is never used for a label [`reviews/2026-11-02-spec-claude-review.md` §3.2].
- Bootstrap p-value (two-sided) = 2 × min(share of resampled estimates ≤ 0, share ≥ 0), floored at 1/10,000 [proposed, OD-28]. Holm-adjusted p-values are computed within each question's family (§6). Every "Yes" and "Reverse" uses them.
- **Label precedence, one table for every question** [decided directions; order proposed, OD-28; `reviews/2026-11-02-spec-claude-review.md` §3.2]. For an estimate θ with a stated "Yes" side and margin δ, define:
  - *Inside* = CI90 ⊂ (−δ, +δ), an open interval, unadjusted [decided, D2];
  - *Yes* = Holm-adjusted p < 0.05 and θ̂ on the stated side [decided];
  - *Reverse* = Holm-adjusted p < 0.05 and θ̂ on the other side [decided].

  Apply the first row that holds:

  | Order | Condition | Label |
  |---|---|---|
  | 1 | Inside | "No" if neither Yes nor Reverse holds; "No (effect below δ)" if one of them also holds (its significance is reported) |
  | 2 | Yes | "Yes" |
  | 3 | Reverse | "Reverse" |
  | 4 | otherwise | "Inconclusive" |

  The rows are exhaustive and exclusive. Each question names θ, its Yes side and δ, and no other label wording.
- **Sensitivity, never a label:** Holm-adjusted TOST p-values (OD-61) are reported beside "No" as "No (Holm-TOST sensitivity)". A disagreement is stated in the text.
- **Planning caveat, never a label (D2):** the planning verdict "cannot decide at this n" (§4) is printed next to the observed label. It never changes a label and never makes a result exploratory.
- **Margins δ** [decided: Ciro, 2026-11-02]: 5 pp accuracy; 2 chrF++; 1 broken word per 100 words; 10% on forward-pass and time ratios, applied on the log scale. For a ratio, Inside means CI90 ⊂ (−log 1.10, +log 1.10) = (−0.0953, +0.0953); "beyond δ" means |θ̂| ≥ δ. Every containment test in this file uses the open interval (no mix of ≤ and <).

### 2.3 Expectations, flags and protocol (design threats DT1–DT7)
[approved by Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, items 4 and 15); thresholds fixed now (D5); the timing items are under OD-72 and the flags under OD-73.]
- **DT1, expectation (Q2.3, full-canvas pairs LL and DR; OD-72):** the dLLM's time is set by the cap and k, not by content, so G mostly tracks the AR's output length in each language. Report G beside an adjusted G (descriptive: a regression on the AR's log output tokens per item). Neither changes a label.
- **DT2 (Q2.2):** see the secondary bullet under Q2.2 (log(1 / content TPF)).
- **DT3, tokens past EOS:** report, per cell and language, the share of generated tokens after each item's first end-of-text token, derived as 1 − Σ `out_tokens_content` / Σ `out_tokens_raw` (`results-schema.md`). Flag a contrast "EOS-imbalanced" if the Spanish and English shares differ by 5 pp or more. Q2.4 keeps its decided numerator; the pre-EOS words are its sensitivity. The flag labels the Q2.3 and Q2.4 rows and changes no label.
- **DT4, timing order and clocks:** the timed batches of each cell are interleaved with the other timed cells in a randomized order (seeded; the seed is recorded in the run manifest). Each timed batch records `timing_order` (its position in the schedule), `gpu_sm_clock_mhz`, `gpu_mem_clock_mhz` and `gpu_temp_c` at its start, and `engine` (`our-loop` or `hf-generate`). Flag a batch whose SM clock is below 95% of the session's maximum. Flagged batches are kept (§5.9) and their count is reported.
- **DT5, truncation imbalance:** flag "truncation-imbalanced" a contrast whose Spanish and English truncation rates (`truncated`) differ by 5 pp or more. The §5.2 sensitivity analysis is then printed beside the primary; neither the primary nor its label changes. The 5 pp value equals the accuracy δ: an imbalance of that size can by itself move an accuracy contrast by δ if every truncated item is wrong.
- **DT6, MMLU-ProX extraction asymmetry:** flag "extraction-asymmetric" if the extraction-failure rates (`mmlu_extraction_failed`) of the two languages differ by 5 pp or more. The symmetric regex (`mmlu_symmetric_correct`, §5.3) is printed beside the primary. The primary stays the lm-eval regex (`mmlu_lmeval_correct`, decided), and no label changes.
- **DT7:** see §5.1 (leading whitespace stripped before the FLORES newline cut).

### 2.4 Timing protocol (DT4)
- GPU exclusive; CUDA events at each forward; no synchronisation except at item edges [decided, `decisions/02` §1.3].
- Q2.3: each item timed once after 5 warmup items [OD-34]. Q2.4: 5 warmup and 10 measured runs per batch [decided]. Dream timing runs use seed 0 only (§2.1).
- The timed batches run in the interleaved order of DT4, and each records the fields named there.

## 3. Questions with a decision rule

Notation: s = item score; BW = pooled broken words per 100 scored words; t = seconds per item at batch 1 in timing mode; NFE = forwards counted in the loop (all roles). Cell names as in `spec.md` §2.1.

### Q2.1 [decided: Ciro, 2026-11-01]
- **Primary outcome:** MMLU-ProX-Lite accuracy (lm-eval regex) and FLORES+ corpus chrF++; one primary per benchmark.
- **Contrast:** D = (dLLM − AR)_es − (dLLM − AR)_en per item, dLLM at its primary point. Pairs: `V2-t0.9` − `QW-ar@v2`; `LL-k2` − `LM-ar`; `DR-k2` − `QW-ar@dream`. FLORES: D on corpus chrF++ per resample, es = en→es, en = es→en.
- **Labels:** §2.2 with θ = D, Yes side negative (the dLLM loses more in Spanish), δ as below.
- **δ:** 5 pp (MMLU-ProX), 2 chrF++ (FLORES).
- **Family:** 3 pairs × 2 benchmarks, m = 6.
- **Gate (not a test; point estimates only):** floor [proposed, OD-33; value fixed before the pilot]: the dLLM's Spanish score at its primary point < 0.5 × its AR's Spanish score on that benchmark → that model does not enter E3 for that benchmark. The MMLU-ProX chance clause (< 15%) is dropped: the gate is checked on MGSM, FLORES and IFEval only (the E3 benchmarks), so MMLU-ProX never enters the gate and the clause cannot take effect [proposed, OD-33; `reviews/2026-11-02-spec-claude-review.md` §3.1]. The point-estimate form and the absence of an MMLU-ProX clause are decided (Ciro, 2026-11-02, `reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 4); the gate values stay [proposed, OD-33]. Checked on MGSM, FLORES and IFEval (E3 benchmarks). Decisive input: the main-run E2 quality cells on non-pilot items; pilot values are previews only (§7).
- **Descriptive (no decision):** the same D on MGSM and IFEval; language fidelity, broken words, grammar, words per item, truncation.

### Q2.2 [decided: Ciro, 2026-11-01; scope 2026-11-02]
- **Primary outcome:** per item, L = log NFE_es − log NFE_en on MGSM-0 (250 items), total NFE [proposed: total, OD-26].
- **Cells:** `V2-t0.9`; `NM-t0.9` if the Nemotron gate passes.
- **Labels:** §2.2 with θ = mean L, Yes side positive (Spanish needs more forwards), δ = log 1.10.
- **δ:** 10% (log scale).
- **Family:** models, m = 2 (m = 1 if Nemotron does not run).
- **Descriptive:** the decomposition of the es/en forwards-per-item ratio into words per item × tokens per word × forwards per token; LLaDA and Dream forwards per output word es vs en.
- **Secondary, no decision value (DT2):** the es − en contrast of log(1 / content TPF), with its CI, beside the primary. It shows whether the forwards difference comes from words, tokens or forwards per token. It is not a co-primary: the decided primary is forwards per problem (`decisions/01` Q2.2), and one primary per question holds (`decisions/02` §3) [proposed, OD-71].

### Q2.3 [decided: Ciro, 2026-11-01]
- **Primary outcome** [proposed, OD-35]: per item, G = log(t_dLLM / t_AR)_es − log(t_dLLM / t_AR)_en, dLLM at its primary point, AR via HF `generate`, both in timing mode at batch 1.
- **Benchmarks for the rule** [proposed, OD-34]: MGSM-0 (all items) and FLORES (all sentences). MMLU-ProX and IFEval timing subsamples are descriptive.
- **Labels:** §2.2 with θ = G, Yes side positive (the dLLM's relative speed is worse in Spanish, i.e. the speedup is smaller), δ = log 1.10.
- **Part (i), per-language speed (a decision with its own family; OD-68):** per language, θ = mean log(t_dLLM / t_AR), Yes side negative ("the dLLM is faster"), δ = log 1.10, labels by §2.2. Family: pair × benchmark × language, m = 12 (16 with Nemotron), separate from the family of G. The Spanish-vs-English interaction G stays the primary outcome (OD-35); part (i) is a decision with its own family, not the primary. Its planning SDE row is in §4.
- **δ:** 10%. **Family:** pair × benchmark, m = 6 (8 with Nemotron).
- **Validity:** every result carries its Q2.6 label.

### Q2.4 [decided: Ciro, 2026-11-01; protocol 2026-11-02]
- **Outcome** [proposed, OD-37; the numerator is the decided one]: per (pair, language, batch B), R_B = log(words/s_AR / words/s_dLLM). The primary words/s is the decided one: the words of the forced-length output, B × forced length ÷ wall ÷ tokens per word, where tokens per word is the canonical re-tokenization of the output text (Q0.1; one rule for every model). Sensitivity, no label: words/s counting only the words before each item's first stop (`out_words` of the cut output) ÷ batch wall time, printed beside the primary. The share of tokens after each item's first EOS (DT3) is reported per cell. Each side's 10 measured runs give a log mean and an SE. CI95 and CI90 come from the Welch t on the difference of log means (df from Welch), not from a bootstrap of 10 runs [`reviews/2026-11-02-spec-claude-review.md` §3.4].
- **Labels per B** (open intervals, §2.2): "equivalent" if CI90 ⊂ (−0.0953, +0.0953); "AR faster" if the CI95 lower end > 0 and R̂_B ≥ 0.0953; "dLLM faster" if the CI95 upper end < 0 and R̂_B ≤ −0.0953; otherwise "unresolved". The labels are exclusive: "equivalent" requires |R̂_B| < 0.0953, and the other two require |R̂_B| ≥ 0.0953 with opposite signs.
- **Result:** the crossover band (largest B labelled "dLLM faster" to smallest B labelled "AR faster" that stays so for all larger B up to OOM) and the OOM batch, per pair and language. A pair with "AR faster" at B = 1 has crossover at B = 1.
- **Spanish vs English:** descriptive: "differs" if the labels differ at any B.
- **Family:** none (descriptive across B) [proposed].

### Q2.6 [decided: Ciro, 2026-11-02] (validity gate)
- **Outcome:** kernel share K = Σ kernel durations (profiler Chrome trace) / wall time, per path and model, on 20 items per language [proposed, OD-39].
- **Rule** [bar proposed 70%, OD-40]: "passes" if the CI95 lower bound ≥ 0.70; "overhead-bound" if the CI95 upper bound < 0.70; "borderline" otherwise. The CI95 is the two-sided 95% percentile interval, by design: this is a measurement-validity bar, not a non-inferiority test. The Q3b.1 guard uses the 5th and 95th percentiles (D3). Kernel time is the sum of kernel durations, as decided; the overlap between kernels (`gpu_kernel_overlap_s`, sum minus union) is recorded beside it, and the union replaces the sum only if a profile shows the overlap is material (Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 12)). The three labels are exclusive and exhaustive by construction.
- **Consequence:** speed results of an "overhead-bound" path are labelled so; for a dLLM path, no speed claims until the loop is optimized [agent's call].

### Q2.8 [agent's call: conditional on the Nemotron GPU gate]
- **Runs only if** the Nemotron GPU smoke test passes; otherwise dropped and logged in `deviation-log.md` Part 2.
- **Contrast:** as Q2.1 with dLLM = `NM-t0.9` and AR = `NM-ar` (same weights).
- **Labels, δ:** as Q2.1. **Family:** 2 benchmarks, m = 2.

### Q2.9 [decided: Ciro, 2026-11-02]
- **Primary outcome:** per item (fixed 100-item subsample per language), I = [log(t_LL-k2 / t_LM-ar) at 8-shot − the same at 0-shot]_es − [the same]_en, timing mode, batch 1, MGSM cap 512.
- **Labels:** §2.2 with θ = I, Yes side positive (the ratio grows more in Spanish), δ = log 1.10.
- **δ:** 10%. **Family:** one primary contrast, m = 1 [proposed, OD-62].
- **Secondary (descriptive):** the same I for `DR-k2` vs `QW-ar@dream` (same subsample) and `V2-t0.9` vs `QW-ar@v2` (all 250); MGSM accuracy 8-shot vs 0-shot per language and model.
- **Dream context overflow:** items whose 8-shot prompt + 512 exceeds 2048 tokens are excluded from Dream's Q2.9 cells in both languages and counted [proposed, OD-62].

### Q3a.1 [decided: Ciro, 2026-11-01]
- **Primary outcome:** per item, DiD = (s_es(k=4) − s_es(k=1)) − (s_en(k=4) − s_en(k=1)), `top-k` × `co-reveal`, per model and benchmark (MGSM accuracy; FLORES chrF++ corpus-level; IFEval prompt-level strict for block models). k = 4 is primary [decided via shell T3a.1].
- **Labels:** §2.2 with θ = DiD, Yes side negative (Spanish drops more), δ as below.
- **δ:** 5 pp / 2 chrF++.
- **Family:** tier 1: Fast-dLLM v2 × {MGSM, FLORES, IFEval} + LLaDA × {MGSM, FLORES}, m = 5. Tier-2 models (Dream, Nemotron) form a separate family.
- **Secondary (no decision):** DiD at k = 2 and 8; slope of DiD on log₂ k [proposed, OD-41]; the per-word matching check (labels compared, method in `spec.md` Q3a.1, OD-42).

### Q3a.2 [decided: Ciro, 2026-11-01]
- **Primary outcome:** DiD of pooled BW: (BW_es(4) − BW_es(1)) − (BW_en(4) − BW_en(1)), per model and benchmark (as Q3a.1).
- **Labels:** §2.2 with θ = DiD of pooled BW, Yes side positive (broken words rise more in Spanish), δ = 1. Its planning SD comes from the bootstrap SE of the pilot contrast (§4.2), not from an assumed per-item SD.
- **δ:** 1 broken word per 100 words. **Family:** as Q3a.1, m = 5.
- **Precondition:** the broken-word validation gate passes in both languages; otherwise Q3a.2 is exploratory only for the failing language's contrast.

### Q3a.3 [decided: Ciro, 2026-11-01] (gate for E3b)
- **Outcome:** exposure E = share of Spanish multi-token words (outputs before the first stop, pooled over the model's E3b guard benchmarks) with ≥ 2 pieces committed in the same forward, at `top-k` k = 4 [definition proposed, OD-43]. Also reported at τ = 0.9 for threshold models, and the share crossing a block or sub-block edge.
- **Rule** [threshold proposed 10%, OD-44; zone default approved, Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 3)]: E3b runs for the model unless the upper bound of the 95% CI of Spanish exposure at k = 4 is below 10%; the point estimate is printed beside the CI. Decisive inputs: the main-run k = 4 cells V2-k4 and LL-k4 (and DR-k4 and NM-k4 in tier 2) on non-pilot items. τ = 0.9 (V2-t0.9) is descriptive. Pilot exposure is a preview only (§7). This keeps the decided wording (E3b does not run when exposure at k = 4 is below the threshold, `decisions/01` Q3a.3) and fixes the zone: a model is excluded only when its exposure is shown to be below 10%.

### Q3a.4 [decided: Ciro, 2026-11-01]
- **Outcome:** at each cost level c (the Spanish forwards per output word of the model's top-k k = 2 and k = 4 cells), each planner's Spanish score interpolated linearly in log(forwards per word) between its neighbouring budget points; no extrapolation [proposed, OD-48]. A planner that does not reach a level has no label at that level.
- **Labels per level** [D4; OD-48]: the top planner is the argmax of the full-sample Spanish score at that level and is fixed; it is not re-selected in resamples. For each other planner j, d_j = score(top) − score(j), with interpolation repeated in every resample. For j, in this order: **tied within δ** if CI90 of d_j ⊂ (−δ, +δ) (unadjusted, as in §2.2); **top ahead** if the (100 × α)th percentile of the bootstrap distribution of d_j is above 0 (one-sided α = 0.025 / (K − 1), where K − 1 is the number of comparisons made with the top planner: [decided: Ciro, 2026-11-02, on the orchestrator's recommendation: item 7 read as Bonferroni over the K − 1 comparisons actually made]); otherwise **inconclusive** for j. The level is **unique best** if every j is top ahead.
- **δ:** 5 pp / 2 chrF++. **Family:** the Holm family of §6 (model × benchmark; tier 1, m = 5) is kept for the question's other outcomes. For the per-comparison level of Q3a.4, α = 0.025 / (K − 1), where K − 1 is the number of comparisons made with the top planner [decided: Ciro, 2026-11-02, on the orchestrator's recommendation: item 7 read as Bonferroni over the K − 1 comparisons actually made]. The decision itself (Ciro, 2026-11-02, `reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 7) said 0.025 / 5; the K table below replaces that constant. Fixing the top planner removes the re-selection artefact (under re-selection every d_j ≥ 0). Simulation on an assumed model under tied planners (`reviews/2026-11-02-proposals/applied/task1.md`, S3): the false "unique best" rate is 4.9% for K = 2, 0.6% for K = 3, 0.2% for K = 4, and 0.03% for K = 5 and K = 6.

**K per model for Q3a.4** (planners applicable at each model, derived from `decisions/01` §5; a default that equals another listed planner is counted once). The SDE rows use K − 1 = 5 (Fast-dLLM v2, the worst case).

| Model | Planners | K | α = 0.025 / (K − 1) |
|---|---|---|---|
| Fast-dLLM v2 (tier 1) | threshold (the model default), top-k, factor, EB-Sampler, PARD, DUS | 6 (5 if DUS does not apply at sub-block 8) | 0.025 / 5 (0.025 / 4) |
| LLaDA (tier 1) | top-k (the low-confidence schedule is the model default), factor, EB-Sampler, DUS | 4 | 0.025 / 3 |
| Dream (tier 2) | top-k (the entropy schedule is the model default), factor, EB-Sampler, DUS | 4 | 0.025 / 3 |
| Nemotron (tier 2) | as Fast-dLLM v2 | — | — |

### Q3a.5 [decided: Ciro, 2026-11-01]
- **Outcome:** regret R = S_es(p*_es) − S_es(p*_en) at each cost level. Both planners are fixed once from the full-sample estimates, as in Q3a.4 (Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 8)): p*_es is the argmax of the full-sample Spanish scores at the Spanish level, and p*_en the argmax of the full-sample English scores at the English level. Neither is re-selected in any resample; only the items are resampled, with the interpolation repeated.
  - **English cost level** [`reviews/2026-11-02-spec-claude-review.md` §3.2; OD-49]: a cost level is defined by top-k with k = 2 or k = 4 (the anchor cells). p*_es is the argmax of the Spanish scores at the Spanish level (Spanish forwards per output word of that top-k cell). p*_en is the argmax of the English scores at the English level (English forwards per output word of the same top-k cell). S_es(p*_en) is read by interpolating the Spanish curve of p*_en at the Spanish level.
- **Labels** [proposed, OD-49], in this order: "carries over" if the 95th percentile of R < δ; else "does not carry over" if the 5th percentile of R > 0 and R̂ ≥ δ; else "inconclusive". "Reverse" does not apply. The labels are exclusive and exhaustive by this order.
- **δ:** 5 pp / 2 chrF++. **Family:** none (one regret per model × benchmark × level, descriptive across levels) [proposed].
  - **Sizing** [measured by simulation, assumed model; `reviews/2026-11-02-proposals/applied/task1.md`, §Simulations]: with the planners fixed from the full sample, under a true tie "carries over" is reached in 35% of MGSM-size runs (n = 250, δ = 5 pp; MC SE 3.4 pp) and in all FLORES-size runs (n = 1012, δ = 2 chrF++; 60 reps). Under a true regret equal to δ, "does not carry over" is reached in 51% of MGSM-size runs and 40% of FLORES-size runs (MC SE 6.3 pp). MGSM labels are therefore mostly "inconclusive" (58% under a tie); the planning verdict "cannot decide at this n" stands.

### Q3b.1 [decided: Ciro, 2026-11-01]
- **Primary outcome:** Spanish, k = 4: Δ = BW(`one-per-word`) − BW(`co-reveal`), per model × benchmark (Fast-dLLM v2: MGSM, IFEval; LLaDA: MGSM, FLORES).
- **Guard** [proposed, OD-52; three states, D3]: for each guard benchmark, take the 5th and 95th percentiles of score(`one-per-word`) − score(`co-reveal`). Each guard benchmark is its own check, unadjusted by Holm. Per benchmark: **passed** if the 5th percentile > −δ_score; **harm shown** if the 95th percentile < −δ_score; **not shown** otherwise (the interval straddles −δ_score). Across the model's guard benchmarks: harm shown on any benchmark → harm shown; passed on all → passed; otherwise → not shown. δ_score = 5 pp (MGSM, IFEval) and 2 chrF++ (FLORES).
- **Labels** (Δ = BW(`one-per-word`) − BW(`co-reveal`), Yes side negative, δ = 1; §2.2 precedence, with the guard state attached to the Yes row):
  1. Inside (CI90 of Δ ⊂ (−1, +1)): "No", or "No (effect below δ)" by §2.2. The guard is not evaluated.
  2. Yes and guard passed: "Yes, guard passed" (adoption candidate).
  3. Yes and guard harm shown: "Yes, quality harm shown" (not adopted).
  4. Yes and guard not shown: "Yes, guard not shown" (not adopted; no quality claim and no cost claim is made).
  5. Reverse: "Reverse".
  6. Otherwise: "Inconclusive".
- **δ:** 1 per 100 words (primary); 5 pp / 2 chrF++ (guard). **Family:** m = 4.
- **Precondition:** Spanish validation gate passed.

### Q3b.2 [decided: Ciro, 2026-11-01]
- **Primary outcomes:** Spanish, k = 4, per model × benchmark: Δ_adj = BW(`one-per-word`) − BW(no-adjacent-pair); Δ_plc = BW(`one-per-word`) − BW(shifted-boundary placebo).
- **Labels** (Δ_adj = BW(`one-per-word`) − BW(no-adjacent-pair); Δ_plc = BW(`one-per-word`) − BW(shifted-boundary placebo); per model × benchmark; Holm m = 8; δ = 1), in this order [proposed, OD-53; `reviews/2026-11-02-spec-claude-review.md` §3.2]:
  1. CI90 of Δ_adj ⊂ (−1, +1): **No (adjacency)**. If Δ_plc is also Yes, the note "placebo also differs" is added.
  2. CI90 of Δ_plc ⊂ (−1, +1): **No (any boundary-like constraint)**.
  3. Δ_adj or Δ_plc is Reverse after Holm: **Reverse**, naming the contrast.
  4. Δ_adj and Δ_plc are both Yes (negative after Holm): **Yes (word identity matters beyond adjacency)**. This would be new.
  5. Otherwise: **Inconclusive**.
- **δ:** 1. **Family:** model × benchmark × control, m = 8.

### Q3b.3 [decided: Ciro, 2026-11-01] (tier 2)
- **Primary outcome:** per model × benchmark: [BW_es(`one-per-word`) − BW_es(`co-reveal`)] − [BW_en(`one-per-word`) − BW_en(`co-reveal`)].
- **Labels:** §2.2 with θ = the DiD of BW, Yes side negative (larger reduction in Spanish), δ = 1.
- **δ:** 1. **Family:** m = 4. **Precondition:** validation gate passed in both languages. **SDE:** the within-language arm SDs are converted with ρ = 0.3–0.5, the same as the DiD rows (main analysis): SD = √(2(1 − ρ)) × within-language SD. ρ = 0 is the sensitivity analysis (§4; OD-75), not the main value.

### Questions without a decision rule
- **Q0.1** (descriptive). Its flag rule: a pair whose tokens per word differ by more than 10% in either language has its per-token comparisons flagged [threshold proposed, OD-32].
- **Q2.5** (descriptive; estimated from batch-1 traces).
- **Q2.7** (scope decision; the AR-loop vs HF ratio is descriptive).
- **Q3b.4** (backlog).

## 4. Smallest detectable effect and its recomputation rule

**Formula** [proposed, OD-29]: SDE = (z₁₋α/(2m) + z₀.₈₀) × SD / √n, with α = 0.05 two-sided, power 0.80, m = the Holm family size (worst case, first step). Three reaches, with the same SD and n:
- **"No" reach, primary** (unadjusted CI90, §2.2): (z₀.₉₅ + z₀.₉₀) × SD / √n = 2.93 × SD / √n. This is the margin at which a true zero effect gives "No" with 80% power.
- **"No" reach, sensitivity** (Holm-TOST, OD-61): (z₁₋₀.₀₅/m + z₀.₉₀) × SD / √n.
- **Guard reach, Q3b.1** (5th percentile, unadjusted): (z₀.₉₅ + z₀.₈₀) × SD / √n = 2.49 × SD / √n.

**Planning verdict** (a caveat, never a label; D2): SDE (Holm) above δ over the whole SD range → "cannot decide at this n"; SDE (Holm) at or below δ at the upper end → "can decide"; otherwise "depends on the variance". It is printed beside the observed label and changes no label.

**ρ** (Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 9)): the planning SD of the DiD rows uses ρ = 0.3–0.5 (main). Sensitivity, ρ = 0: the DiD SD is 0.548–0.775, and Q2.1 MMLU-ProX (Holm SDE 7.9 pp) and Q2.8 MMLU-ProX (7.0 pp) then cannot decide.

**Provisional values before the pilot** (variance assumptions in `spec.md` §2.8, all [hypothesis]; n − 50 in brackets, for the case where the pilot is held out):

| Question × benchmark | n (n − 50) | m | SDE, Holm (n − 50) | "No" reach, unadjusted CI90 (primary) | Holm-TOST reach (sensitivity) | δ | Planning verdict at n |
|---|---|---|---|---|---|---|---|
| Q2.1 MMLU-ProX | 588 (538) | 6 | 5.6 pp–9.3 pp (5.8 pp–9.7 pp) | 4.7 pp–7.8 pp | 5.9 pp–9.8 pp | 5 pp | cannot decide at this n |
| Q2.1 FLORES | 1012 (962) | 6 | 0.88–1.64 (0.90–1.68) | 0.74–1.38 | 0.92–1.73 | 2 chrF++ | can decide |
| Q2.2 MGSM (log NFE ratio) | 250 (200) | 2 | 4.0%–8.1% (4.5%–9.1%) | 3.8%–7.7% | 4.2%–8.5% | 10% | can decide |
| Q2.3 MGSM, all items | 250 (200) | 6 | 6.8%–14.1% (7.7%–15.9%) | 5.7%–11.7% | 7.2%–15.0% | 10% | depends on the variance |
| Q2.3 FLORES, all sentences | 1012 (962) | 6 | 3.3%–6.8% (3.4%–7.0%) | 2.8%–5.7% | 3.5%–7.2% | 10% | can decide |
| Q2.3 part (i), MGSM per language | 250 (200) | 12 | 7.3%–15.1% (8.2%–17.0%) | 5.7%–11.7% | 7.7%–16.0% | 10% | depends on the variance |
| Q2.3 part (i), FLORES per language | 1012 (962) | 12 | 3.6%–7.2% (3.7%–7.4%) | 2.8%–5.7% | 3.8%–7.7% | 10% | can decide |
| Q2.3 100-item subsample | 100 | 6 | 11.0%–23.2% | 9.2%–19.2% | 11.7%–24.7% | 10% | cannot decide at this n |
| Q2.8 MMLU-ProX | 588 (538) | 2 | 4.9 pp–8.2 pp (5.1 pp–8.6 pp) | 4.7 pp–7.8 pp | 5.2 pp–8.7 pp | 5 pp | depends on the variance |
| Q2.8 FLORES | 1012 (962) | 2 | 0.78–1.45 (0.80–1.49) | 0.74–1.38 | 0.82–1.53 | 2 chrF++ | can decide |
| Q2.9 MGSM, LLaDA / Llama-3 | 100 | 1 | 5.8%–15.0% | 6.0%–15.8% | 6.0%–15.8% | 10% | depends on the variance |
| Q3a.1 MGSM | 250 (200) | 5 | 8.4 pp–14.0 pp (9.4 pp–15.7 pp) | 7.2 pp–12.0 pp | 8.8 pp–14.8 pp | 5 pp | cannot decide at this n |
| Q3a.1 FLORES | 1012 (962) | 5 | 0.86–1.61 (0.88–1.65) | 0.74–1.38 | 0.91–1.70 | 2 chrF++ | can decide |
| Q3a.1 IFEval (block) | 541 (491) | 5 | 5.7 pp–9.5 pp (6.0 pp–10.0 pp) | 4.9 pp–8.2 pp | 6.0 pp–10.1 pp | 5 pp | cannot decide at this n |
| Q3a.2 MGSM (BW per 100 words) | 250 (200) | 5 | 0.65–1.30 (0.72–1.45) | 0.56–1.11 | 0.68–1.37 | 1 | depends on the variance |
| Q3a.2 IFEval (block) | 541 (491) | 5 | 0.44–0.88 (0.46–0.93) | 0.38–0.75 | 0.47–0.93 | 1 | can decide |
| Q3a.2 FLORES | 1012 (962) | 5 | 0.54–1.07 (0.55–1.10) | 0.46–0.92 | 0.57–1.13 | 1 | depends on the variance |
| Q3a.4 MGSM (top vs j) | 250 (200) | 5 (V2); 3 (LL) | 6.8 pp–10.8 pp (7.6 pp–12.1 pp) | 5.8 pp–9.3 pp | 7.2 pp–11.4 pp | 5 pp | cannot decide at this n |
| Q3a.4 FLORES (top vs j) | 1012 (962) | 5 (V2); 3 (LL) | 0.43–0.86 (0.44–0.88) | 0.37–0.74 | 0.45–0.91 | 2 chrF++ | can decide |
| Q3a.4 IFEval (top vs j) | 541 (491) | 5 (V2) | 4.6 pp–7.3 pp (4.9 pp–7.7 pp) | 4.0 pp–6.3 pp | 4.9 pp–7.8 pp | 5 pp | depends on the variance |
| Q3a.5 MGSM (regret) | 250 (200) | 1 | 5.6 pp–8.9 pp (6.3 pp–9.9 pp) | 5.8 pp–9.3 pp | 5.8 pp–9.3 pp | 5 pp | cannot decide at this n |
| Q3a.5 FLORES (regret) | 1012 (962) | 1 | 0.35–0.70 (0.36–0.72) | 0.37–0.74 | 0.37–0.74 | 2 chrF++ | can decide |
| Q3b.1 BW, MGSM | 250 (200) | 4 | 0.42–0.84 (0.47–0.94) | 0.37–0.74 | 0.45–0.89 | 1 | can decide |
| Q3b.1 BW, IFEval (block) | 541 (491) | 4 | 0.29–0.57 (0.30–0.60) | 0.25–0.50 | 0.30–0.61 | 1 | can decide |
| Q3b.1 BW, FLORES (LLaDA) | 1012 (962) | 4 | 0.42–0.84 (0.43–0.86) | 0.37–0.74 | 0.44–0.89 | 1 | can decide |
| Q3b.2 BW, MGSM | 250 (200) | 8 | 0.45–0.90 (0.51–1.01) | 0.37–0.74 | 0.48–0.96 | 1 | can decide |
| Q3b.2 BW, IFEval (block) | 541 (491) | 8 | 0.31–0.61 (0.32–0.65) | 0.25–0.50 | 0.32–0.65 | 1 | can decide |
| Q3b.2 BW, FLORES (LLaDA) | 1012 (962) | 8 | 0.45–0.90 (0.46–0.92) | 0.37–0.74 | 0.48–0.95 | 1 | can decide |
| Q3b.3 BW, MGSM (tier 2) | 250 (200) | 4 | 0.42–1.00 (0.47–1.12) | 0.37–0.88 | 0.45–1.05 | 1 | can decide |
| Q3b.3 BW, IFEval (tier 2) | 541 (491) | 4 | 0.29–0.68 (0.30–0.71) | 0.25–0.60 | 0.30–0.72 | 1 | can decide |
| Q3b.3 BW, FLORES (tier 2) | 1012 (962) | 4 | 0.42–0.99 (0.43–1.02) | 0.37–0.87 | 0.44–1.05 | 1 | can decide |

Not in the table: the Q2.4 batch row, which uses the Welch t(18) instead of z (10 vs 10 runs, CV 2–5% per run [hypothesis]): SDE 2.7–6.9% (z gave 2.5–6.5%); verdict "can decide" per batch size. The Q3b.1 guard row, one-sided and unadjusted, at n = 250 / 541 / 1012: MGSM 3.5–6.1 pp (depends on the variance), IFEval 2.4–4.1 pp (can decide), FLORES 0.23–0.47 chrF++ (can decide). The Q3b.3 MGSM upper end is 1.00 (can decide, at the boundary). Q3a.4 rows: the m column gives K − 1 for Fast-dLLM v2 (K − 1 = 5, the worst case shown). For LLaDA (K − 1 = 3) the SDE coefficient is 3.236 instead of 3.418: MGSM 6.5–10.2 pp, FLORES 0.41–0.81 chrF++; the verdicts are unchanged (MGSM cannot decide, FLORES can decide). If DUS does not apply to Fast-dLLM v2 (K = 5), its coefficient is 3.339 (the values are × 0.977). The Holm-TOST column keeps the tier-1 family m = 5.

**Planning recomputation rule** (fixed now; a planning caveat only, D2) [proposed, OD-29, OD-69]:
1. After the pilot, estimate the SD of each primary contrast from the variance source of §4.2. For a pooled ratio or a corpus metric, SD_pilot = SE_boot × √n_pilot, where SE_boot is the paired bootstrap SE of the contrast on the pilot items. The SE at the main n is SE_boot × √(n_pilot / n_main). The earlier wording applied √(n_pilot/n_main) to an SD and divided by √n_main again, which understated the SDE by a factor of √n_main. Check: FLORES SD 8, n_pilot 50, n_main 1012, Holm m = 6: 0.875 by either route.
2. Compute the SDE, the "No" reach and the guard reach with the same formulas, m and the main n (n or n − 50, per OD-10).
3. Apply the planning verdict to the point estimate of SD; also report the values at the upper end of the 80% interval of SD.
4. Write the values as a dated addendum in §4.1 and in `results/<exp>/sde.csv` before any main-run data is analysed. A changed planning verdict is reported, not treated as a deviation.
5. δ is not changed. The planning verdict never changes an observed label (D2).

### 4.1 Addendum: SDE after the pilot
(empty until the pilot has run)

### 4.2 Variance sources for the planning SDE (`reviews/2026-11-02-spec-claude-review.md` §3.2)
[proposed, OD-69; planning caveat only]

| Question | Variance source | Available before the main runs? |
|---|---|---|
| Q2.1 (MMLU-ProX, FLORES) | pilot items, the question's own cells (V2-t0.9, QW-ar@v2, LL-k2, LM-ar, DR-k2, QW-ar@dream) | yes |
| Q2.2 | pilot NFE of V2-t0.9 (exact counts, no timing needed); NM only if its gate passes | yes, V2 only |
| Q2.3 | timed runs of the pilot if timing mode exists at pilot time; otherwise the first timed runs of the Q2.3 cells, before any Q2.3 analysis | only if timing mode exists |
| Q2.4 | the 10 measured runs per side of each batch | no (batched, not in the pilot) |
| Q2.8 | the Q2.8 cells | no (NM not in the pilot) |
| Q2.9 | the first Q2.9 timing runs on the 100-item subsample | no (8-shot and the subsample are outside the pilot) |
| Q3a.1, Q3a.2 | pilot cells V2-k1, V2-k4, LL-k1, LL-k4 (exactly the DiD cells); Dream from its own cells | yes (Dream is tier 2) |
| Q3a.4, Q3a.5 | proxy: within-language difference of two existing pilot cells of the same model (for example V2-k1 vs V2-k4); then the E3a-2 planner cells, before analysis | proxy only |
| Q3b.1–Q3b.3 and guards | proxy: none in the pilot; the E3b arms' own items, before analysis | no |
| Q2.1 floor and Q3a.3 exposure gates | preview from the pilot; decisive values from the main cells (§3) | preview only |

Pooled ratios and corpus metrics (broken words, IFEval instruction-level, grammar, chrF++) take their SD from the bootstrap SE (§4, rule 1). A late variance source changes a caveat, never a result (D2).

## 5. Exclusion rules

[decided where marked; the rest proposed: spec-writer, OD-54]

1. **End of output:** every output is cut at the first end-of-text token, the same way for dLLM and AR [decided]. FLORES outputs are also cut at the first newline [decided]. Leading whitespace is stripped before this cut, so that an output that starts with a newline is not cut to nothing [proposed, DT7, OD-74].
2. **Truncation:** an output is truncated if it reaches the cap with no stop token (block and AR models) or has no stop token inside the canvas (full-canvas models). Truncated items **stay** in every primary analysis with the score they get; excluding them would condition on a post-treatment variable. The truncation rate is reported per cell and language. Sensitivity analysis: drop items truncated in any cell of the contrast. Flag (DT5): a contrast whose Spanish and English truncation rates (`truncated`) differ by 5 pp or more is labelled "truncation-imbalanced", and the sensitivity analysis is printed beside the primary. The flag changes no label [OD-73].
3. **Extraction failures** (MGSM, MMLU-ProX): scored 0, as lm-eval does; the failure rate is reported per cell and language. Sensitivity: MGSM `strict-match`, MMLU-ProX symmetric regex (both secondary). Flag (DT6): if the extraction-failure rates (`mmlu_extraction_failed`) of the two languages differ by 5 pp or more, the MMLU-ProX contrast is labelled "extraction-asymmetric" and the symmetric regex (`mmlu_symmetric_correct`) is printed beside the primary. The flag changes no label [OD-73].
4. **Special tokens:** removed before word-level metrics (chat markers, EOS, padding). A mask token left in a final output marks the item "invalid"; it is excluded from every cell of that contrast and counted. A decode error (for example Dream sampling `<|mask|>`, which the harness turns into an error [sourced: `vault/50-maps/open-questions.md`]) is retried once with the same seed; a persistent failure is excluded from every cell of the contrast and counted.
5. **Last word of a truncated output:** excluded from broken-word counts (the cap may have cut it).
6. **Words not scored for broken words:** runs with no letters; tokens with digits; all-capital acronyms; capitalized words not at the start of a sentence (names); pieces that are only punctuation. (These mirror the H-001 draft preregistration's provisional exclusions.)
7. **Dream context:** an item whose prompt + cap exceeds 2048 tokens is excluded from Dream's cells in both languages and counted (checked with the tokenizer before any run).
8. **Pilot items:** held out from every main analysis. This default is fixed at approval (OD-10, OD-69). Option X14 (do not hold out the pilot) is available only before the pilot starts; after the pilot it is a deviation (§9).
9. **Nothing else** is excluded. Outliers in timing are kept; p95 is reported.

## 6. Multiplicity

- One primary outcome per question [decided]; Holm within each question's family (listed per question in §3) [decided: over model × benchmark].
- Families are not pooled across questions. Tier-2 models form their own family within a question.
- Secondary outcomes, descriptive benchmarks and sensitivity analyses get no multiplicity correction and carry no decision value. Exception, decided in the question: Q2.3 part (i) is a decision with its own family (OD-68).

## 7. How the pilot is used

[decided: the pilot measures time per generation and variance, checks Dream's context fit, and checks LLaDA and Dream quality at 2 and 4 tokens per step; the rest proposed: spec-writer, OD-12, OD-13, OD-18]

1. **Variance and planning SDE:** the pilot gives the SD inputs of §4.2. The SDE is a planning caveat only (D2). It never sets δ and never changes a label.
2. **Time per generation:** recompute the GPU-hours with `bench.py plan`. Budget cuts follow the priority order of `spec.md` §12.3, approved with this file (OD-69, Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 1)). A cut may use pilot timing and pilot SD, never pilot effect estimates. Each cut is written to `deviation-log.md` Part 2 before the affected main runs.
3. **Dream context fit:** tokenizer-only check of every item (MGSM-8 included).
4. **LLaDA and Dream at 2 and 4 tokens per step:** if MGSM accuracy at 2 tokens per step is below the Q2.1 floor **in Spanish** (the floor's language, §3 Q2.1), the pilot stops for that model, and its main runs wait for a decision recorded in `deviation-log.md` Part 2. Keeping the primary point is the no-deviation branch. Changing it is a post hoc deviation, and both versions are reported (§9) (OD-13).
5. **MGSM cap** [decided rule]: 384 if every Spanish pilot cell (each model that runs MGSM) has truncation at 384 below 1%; otherwise 512. Recorded as a dated addendum.
6. **LLaDA EOS suppression on FLORES:** run both settings on the 50 pilot sentences per direction, pooled over both directions. Choose the setting with the lower share of outputs shorter than 3 words (a validity criterion, not the score). On a tie, off. Recorded as a dated addendum.
7. **E3a-2 calibration** (fixed rule; OD-70): the cost target is 0.292 forwards per token, the mean over the budget points (Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 2)). The three budget targets are the top-k k = 2, 4 and 8 forwards per token on the pilot (pooled es and en), rescaled so that their mean is 0.292 (the reading adopted here; the mean is the decided item). The planner parameters (τ, factor, EB γ, PARD k, DUS dilation) come from a grid fixed in the harness config before the pilot and listed in `deviation-log.md` Part 1; the grid values are still open and must be proposed before the pilot. For each budget point, the grid value whose pilot mean forwards per token is closest to its target in log space is chosen; a tie goes to the smaller parameter value. Recorded as a dated addendum before any E3a-2 main run. LLaDA E3a-2 (49 h) is inside the 192 h tier-1 total; its status is deferred to the cut discussion (OD-46), and cut X2 removes it.
8. **AR path parity:** on 10 pilot items per language, compare the greedy outputs of `QW-ar` and `LM-ar` through our loop with HF `generate`. Report the number of identical outputs in `deviation-log.md` Part 2 before E2. A mismatch is reported; it changes no label unless a human records a deviation.
9. **Broken-word τ_Z:** tuned on the development half of the human-labelled sheets, not on pilot outputs.
10. Pilot outputs are not used to test any hypothesis.
11. **Gates, fixed before the pilot** (OD-44, OD-33): the Q2.1 floor and the Q3a.3 exposure threshold are decided on the main-run cells named in §3. The Q2.6 bar is decided on its own profiling sample (OD-39), run before any speed claim. Pilot values are previews, reported in the addendum, and are never decisive inputs.
12. **Pilot hold-out:** the pilot is held out from every main analysis (OD-10; §5.8). The pilot items are held out, so each n drops by 50 (Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 1)). X14 is not available after the pilot starts (OD-69).
13. **Pre-approved branches:** the Q2.8 drop (Nemotron gate fails), a model's exit from E3 by the floor gate, and an E3b run that does not start (Q3a.3) are fixed now. Each is logged with its date in `deviation-log.md` Part 2 when it happens (§9).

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
- Planning labels ("cannot decide at this n") never make a result exploratory. They are printed beside the observed label (§2.2).

## 9. Deviation policy

- Any change to this file, to `spec.md` design items, or to `results-schema.md` after approval is a deviation.
- Every deviation is written in `deviation-log.md` **Part 2** before the affected analysis is run, with: date, item, change, reason, and who approved it (a human).
- Values that the pilot may set are those listed in §7 only. Any other pilot-based choice is a deviation.
- A deviation decided after seeing main-run data is marked "post hoc", and the affected result is reported both ways or as exploratory.
- Dropping Q2.8 because the Nemotron gate fails, a model leaving E3 by the Q2.1 floor gate, and E3b not running by the Q3a.3 gate are pre-planned branches, not deviations, but they are also logged in Part 2 with their date.
- Pre-registration-time divergences from external protocols are in Part 1.
