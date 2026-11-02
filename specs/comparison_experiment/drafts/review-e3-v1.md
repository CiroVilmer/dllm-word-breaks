# Review of questions-v1: shared setup, E3a, E3b

Labels: [S] = I read it in this task (location given), [H] = my inference or arithmetic, [U] = could not verify.

## Overall

The questions are pointed at the right things, but four design flaws affect every E3 question:

1. **Some estimands condition on post-treatment variables.** Binning items by realized TPF is one; within-run co-commit comparisons are another.
2. **Many arms cannot actually be matched on TPF.**
3. **The "No" side cannot be reached on MGSM at any margin that matters.**
4. **The grid is far beyond what one L4 can run.**

## Shared setup (E3-relevant)

- **TPF definition.** TPF must exclude committed EOS/pad tokens. On full-canvas models (LLaDA, Dream, MDLM), the tail after EOS gets filled with EOS. English outputs are shorter in tokens, so English TPF and NFE are inflated mechanically [H]. Define content-TPF as tokens before the first EOS divided by forwards up to its commit, and report both versions.
- **Per-language generation budget.** A per-language budget confounds full-canvas results. At fixed k, steps = L/k, so the two languages get different canvases and NFE. Jazbec et al. report that heuristic samplers degrade as the canvas grows (BL = L = 256 vs semi-AR, §4.2 [S]; also the L = 512 transfer [S, l.726]). Use one L per benchmark for both languages, chosen so Spanish truncation stays below a pre-fixed rate.
- **Block length is unspecified for LLaDA and Dream.** "Full canvas" vs the official semi-AR block (32) is a major factor: all heuristic samplers drop at BL = L (Jazbec §4.2 [S]). For Fast-dLLM v2, state block 32 / sub-block 8, the default per PARD §5 [S, l.584]. Sub-block boundaries serialize word pieces by construction (Anchoring Obs. 3.1 [S]). Report the % of multi-token words that straddle a boundary.
- **Equivalence margin δ "from pilot discordance".** This sets δ from noise, not from what matters. Take an MGSM DiD per item, D = Δes − Δen. With discordance d ≈ 0.2 per language [assumption], Var ≈ 0.4, so SE ≈ √(0.4/250) ≈ 4.0 pp [H]. Under the stated rule (95% CI inside ±δ), "No" needs δ ≥ 1.96·SE ≈ 7.8 pp even when the true effect is 0. It needs δ ≈ 3.2·SE ≈ 13 pp for 80% power [H]. Rule instead: fix δ substantively first, compute the required n, and mark the benchmark "cannot decide No" when n is too small.
- **Noise floor.** In the Anchoring paper, SDAR baselines produce identical text across processes for only 7.0–45.9% of problems (Anchoring §B, l.536 [S]). Add an anchor-vs-anchor rerun on the L4 (same batch and sharding) as a null cell. For Dream, use common random numbers (same seed per item across cells). CaRE finds temperature dominates its metric variance (abstract, Table 1 [S]), so Dream's T = 0.1 noise has to be in the CI.
- **Ordering score is a hidden arm.** Dream defaults to entropy order. EB-Sampler found confidence best for LLaDA and entropy best for Dream (App. D.1 [S]). Hold the order fixed within every comparison and state it.
- **MGSM at high parallelism partly measures answer-marker breakage.** Anchoring gains +5.8–20.8 pts on GSM8K in the most parallel setting under strict extraction, but only 3.3–12.5 under lenient extraction (abstract [S]). Spanish markers ("La respuesta es") tokenize differently, so a breakage es−en DiD is plausible [H]. Make lenient last-number extraction primary, and report the parse-failure rate per language and cell.
- **Broken-word metric.** Precision ≥ 0.80 is not enough for an es−en contrast. If recall differs by language, the DiD is biased [H]. Require recall too, measured per language and per cell type (anchor vs parallel). The English dictionary and exclusions are not specified (H-001 prereg is Spanish-only [S]). This is blocking: 0/50 human labels exist (issue #14 [S]).
- **Word definition.** Not defined. Proposal: a word starts at a token carrying a leading-space marker, or after a newline or punctuation, using the tokenizer's own pre-tokenizer. Separate classes: pure digit runs (Qwen splits numbers into digits [U for each tokenizer]) and punctuation. Digit runs dominate MGSM and affect both languages equally, so they dilute any es-specific effect.

## E3a

**Q3a.1 (parallelism degrades es more)**
- *Clarity / estimand.* "TPF bins for adaptive rules" conditions on realized TPF, which is post-treatment: at the same τ, Spanish items land in different bins, and easier items land higher [H]. Use fixed-k cells for the item-paired DiD, where exposure is matched by construction. For adaptive rules, compare at curve level: interpolate mean quality at a common mean forwards-per-word (or per item) and bootstrap the whole curve over items. Pre-specify whether parallelism is matched per token or per word; the professor asks for per word.
- *Decision.* "Monotone in parallelism" is undefined under noise and drains power. Replace it with one primary cell (k = 4) plus a pre-specified trend test (slope of DiD on log k).
- *Power.* MGSM MDE ≈ 2.8·4.0 ≈ 11 pp, or ≈ 13 pp after Holm across 3 models. IFEval with d ≈ 0.25: SE ≈ √(0.5/541) ≈ 3.0 pp, MDE ≈ 8.5 pp. FLORES chrF++, assuming the SD of per-sentence DiD is about 14: SE ≈ 0.44, MDE ≈ 1.2 chrF [all H; discordances assumed]. ParallelBench says standard math and code benchmarks do not capture parallel-decoding degradation (abstract [S]). Expect weak sensitivity on MGSM and MMLU.
- *MMLU-ProX.* If the answer is a letter, output is about one token and there is no parallelism exposure. Drop it from E3, or require CoT.
- *Decision value.* The "If no" branch is a non sequitur. Ask the cleaner question directly: (dLLM − AR)es−en gap at the anchor vs at the operating point. That decomposes Q2.1.
- *Verdict:* **rewrite.** "For model M, on MGSM (lenient EM) and IFEval, at top-k k = 4 (confidence order, fixed L and block), is the per-item DiD [(es_k4 − es_anchor) − (en_k4 − en_anchor)] < 0? Yes if the Holm-adjusted 95% CI < 0; No if the 90% TOST CI ⊂ ±δ (δ fixed now); else inconclusive." Adaptive rules become a secondary curve-level analysis.

**Q3a.2 (broken words and co-commit)**
- (i) has no yes/no rule at all, and (ii) is used as the gate for E3b. That conflicts with the H-001 draft prereg, which declares the within-run comparison secondary with no decision value [S]. Align the two, or supersede H-001 explicitly.
- (ii) is confounded beyond confidence. Under a threshold rule, pieces are co-committed only when all are confident at once, so co-committed words are selected to be easy [H]. Piece count, word frequency and block-boundary position also drive both co-commit and breakage. Conditioning on confidence cannot fix this; only the intervention (E3b) can.
- *Verdict:* (i) **rewrite** as a fixed-k DiD on broken words per 100 words (es vs en, k = 4 vs anchor), with yes/no rules. (ii) **demote** to descriptive. Gate E3b instead on **exposure**: the % of generated Spanish multi-token words whose pieces were co-committed at the operating point. If it is below a pre-fixed value, word arms cannot move scores. This also replaces E0's es−en < 5 pp gate, which is the wrong quantity: Q3b.1 is within-Spanish.

**Q3a.3 (rankings carry over)**
- "Best en rule within δ of best es rule" compares scores across languages, and it is ill-posed. The decision-relevant version is regret: R = Q_es(best_es) − Q_es(argmax_en). Bootstrap the selection itself. AUC needs a common forwards range with interpolation, because the rules cover different NFE ranges. CaRE shows compute matching reverses published rankings (abstract [S]), so "published English rankings" is not a stable reference.
- *Verdict:* **rewrite** as a regret-equivalence test, tier 2.

## E3b

- **±5% TPF matching under threshold is infeasible without per-arm, per-language τ tuning on the evaluation items.** Word-serial and one-per-word drop accepted tokens, and the PARD prefix stops at the first failure (§4, l.377 [S]). DUS's NFE is set by the block size, O(log B) per block (abstract, l.79 [S]); used as a post-filter it gives "matched or modestly higher NFE" (l.84–86 [S]). Make **fixed top-k the primary design**: counts match exactly. PARD's own static leftmost-k ablation exists (l.804 [S]). Specify a fallback, fixed in advance, for when fewer than k positions are eligible, and report the shortfall. Threshold becomes a secondary NFE-to-target comparison (Sakurai Table 27 definition: smallest measured mean NFE that meets the target, no interpolation [S, l.4863]), with τ tuned on a held-out pilot split.
- **`random-paced` is not a placebo.**
  - Random grouping beats confidence grouping by 2.1–2.7 bits/token NLL at matched batch (serial depth §6.2 [S]).
  - Random top-k beats confidence top-k on dependent tasks (ParallelBench §5 [S, l.1033]).
  - SetCommit's unrestricted random gives +1.04 pp [−2.19, 4.17] (App., l.857 [S]).
  - Define it as follows: same candidate pool as co-reveal (top-k or > τ), same count as the word arm, dropped positions chosen uniformly at random.
- **Missing placebo for word identity (Q3b.2).** Add a **shifted-boundary placebo**: the one-per-word constraint applied to fake word boundaries with the same piece-count distribution. Add a word-agnostic **no-adjacent-pair** rule under the same count rule. SetCommit's controls (confidence + spacing, stratified random, shuffled risk; Table 2 [S]) are the same family.
- **SetCommit includes remasking.** Its "exchange" withdraws earlier commitments (§3.3, l.68, l.265–284 [S]), which the irreversible harness cannot do. Only "selection only" is admissible: +3.5–5.4 pp over the host at 32 NFE (Table 2, l.477 [S]).
- **LSP is not word-agnostic.** It snaps to delimiters such as punctuation, newline and code symbols, motivated by avoiding commits that end mid-word (§3, l.137 [S]); whether whitespace counts is [U]. Its block size is adaptive (25–50% of the suffix [S]), so it cannot be matched. Keep PARD (static-k) as the contiguous-prefix control. Keep LSP as tier 3 or drop it.
- **Power.** Reported grouping effects on accuracy are 3.5–5.4 pp (SetCommit selection [S]), below the MGSM MDE of about 8 pp for a within-language paired contrast (SE ≈ √(0.2/250) ≈ 2.8 pp, assuming d = 0.2) [H]. Q3b.3, the arm × language interaction, needs about 11 pp [H]. Make **broken words per 100 words the primary outcome** (count data, more power). The score becomes a non-inferiority guard with a fixed margin. Run at the most parallel fixed k. The handwritten long-form prompts and the IFEval responses give more words than MGSM.
- **Q3b.1:** **rewrite.** "In es, at top-k k = 4, does `one-per-word` lower broken words per 100 words vs `co-reveal` (CI < 0), with lenient MGSM EM / IFEval non-inferior within δ?" Pick one primary word arm; the others are secondary.
- **Q3b.2:** **keep, with new controls.** The contrast is word arm vs shifted-boundary placebo and vs no-adjacent-pair, at identical k.
- **Q3b.3:** **keep as tier 2.** It is underpowered on scores and feasible only on broken words.
- **Q3b.4:** **drop to backlog.** It needs an interface change, and SetCommit's exchange already shows that repair adds gains (Table 2 [S]).
- **Block-family stratification.** Good. Add one more fact: on LLaDA, pure AR order is worst, while on SDAR it is best (PARD §3, l.151 [S]). Expect arm × family interactions, and do not pool across families.

## Planner list

- **Missing:**
  - pure left-to-right top-1 (the AR order);
  - leftmost-k (PARD static);
  - margin and entropy orderings, at least the model's default order;
  - no-adjacent-pair;
  - shifted-boundary placebo;
  - optionally, the public Learn2PD checkpoint (LLaDA only, Sakurai l.409 [S]) as a learned reference. Keep it open, tier 3.
- **Redundant:** the E3a "random order" top-k and E3b `random-paced` overlap, so define one. The EB γ grid and the factor rule are both adaptive confidence rules: keep one γ and one factor value per model unless Q3a.3 is promoted. Full SetCommit and Q3b.4 are not admissible.

## Missing questions

1. Exposure: per language and cell, the % of multi-token words co-committed and straddling a block boundary. This is cheap, from the E3a traces, and it gates E3b.
2. Does the Q3a.1 conclusion change when parallelism is matched per word instead of per token?
3. Answer-format breakage: parse failures under parallelism, es vs en.
4. Language fidelity vs parallelism (code-switching) as a separate failure from broken words. H-001 notes that LLaDA and Dream show non-Spanish words even at one token per step [S].
5. A determinism null cell.

## Minimal outputs

1. **Fig. E3a-1.** Quality (normalized to own anchor) vs forwards per word, one panel per model × benchmark, es/en overlaid with bootstrap bands; Q3a.1 and Q3a.3.
2. **Table E3a-1.** Primary DiD, CI, Holm-adjusted p, achieved MDE and decision label per model; Q3a.1.
3. **Table E3a-2.** Validity: content-TPF vs raw TPF, truncation, parse failures, exposure, boundary straddle, per language and cell; all questions.
4. **Fig E3a-2.** Broken words per 100 words vs k, es vs en, stacked by type; Q3a.2(i).
5. **Table E3a-3.** Regret of the en-chosen rule in es, with CI; Q3a.3.
6. **Fig E3b-1.** Forest plot of paired difference vs co-reveal (broken-word rate and score) per arm, es | en, at fixed k; Q3b.1–3.
7. **Table E3b-1.** Realized TPF per arm, eligibility shortfall, match pass/fail; validity.

## Cost (one L4, batch 1)

- **Assumptions [H].** About 15 s per generation averaged over parallel cells. Anchor cells take 25–45 s at 256 tokens (repo fallbacks are hypotheses; only Dream ≈ 37 s is measured, `bench/plan.py` [S]). Per model and cell, 2 × (250 + 541 + 658 + 1012) ≈ 4,900 generations.
- **E3a as written:** about 20 cells, so ≈ 4,900 × 20 × 15 s ≈ 410 h per model, about 1,200 h for 3 models, more with Dream's 2 seeds. **E3b:** about 9 arms × 2 settings ≈ 370 h per model. **Unaffordable.**
- **Tier 1.** Fast-dLLM v2 7B plus LLaDA, MGSM + IFEval, k ∈ {1, 2, 4, 8}, τ ∈ {1.0, 0.9, 0.7}, both languages: 7 × 1,582 × 2 models × 15 s ≈ 92 h. Then E3b at k = 4 with about 6 arms: about 80 h.
- **Not yet implemented** (`decoding/planners/__init__.py` [S]): every arm except top-k, threshold and co-reveal. That is factor, EB, all word rules, random-paced, DUS, SetCommit-selection, PARD and LSP.

## Could not verify

- Tokenizer digit-splitting for each model.
- Whether LSP's delimiter set includes whitespace.
- The discordance rates and SDs behind every MDE (assumed).
- MMLU-ProX output format.
- Real per-cell L4 timings.
- Whether the harness counts EOS fills in TPF.
- Fast-dLLM v2's sub-block behavior in our harness.
- Sakurai/SetCommit numbers apply to English GSM8K only; none of them transfer to Spanish by default.
