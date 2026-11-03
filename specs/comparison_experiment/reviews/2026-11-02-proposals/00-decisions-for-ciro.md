# Decisions for Ciro (phase 1, 2026-11-02)

Every item marked "needs Ciro" in the five proposals, merged where two proposals raise the same question, most important first. There are **23 items**. Items 1 and 2 must be settled before the pilot. Item 22 waits for the cut discussion, since you asked for no new runs now. Recommendations come from the proposing agent unless marked otherwise. "OD" means an entry of `open-decisions.md`.

Terms: a **pilot** is the small trial run before the main experiment; a **Holm correction** avoids false "wins" when many comparisons are tested together; **L4-hours** is the GPU time the budget counts.

### 1. Settings to approve before the pilot (OD-69, OD-10)

**Question.** Do you approve, before any pilot run: the list of values the pilot may set, the order of budget cuts, and holding the pilot's items out of the main analysis?
**Options.** Approve as written, or change them.
**Recommendation.** Approve as written (Task 1). The pilot may set only values that a fixed rule picks, and holding it out is the conservative default.
**Impact.** Blocks the pilot. Holding out lowers each sample size by 50. Not holding out (X14) saves about 25 L4-hours, but only if decided before the pilot.
**Pointers.** Task 1 P7, P8, P11; `open-decisions.md` §2.

### 2. Calibration target for the E3a-2 budget points (OD-70)

**Question.** The planner settings for the cost-matched runs are calibrated on pilot items. Which grid of settings is fixed before the pilot (the values must be yours; no proposal invents them), and which cost target: 0.318 forwards per token (implied by the cost table) or 0.292 (the k = 2, 4, 8 target)?
**Recommendation.** 0.292 (Task 3 P19). It saves about 16 L4-hours: 192 h instead of 208 h for tier 1.
**Pointers.** Task 1 P8 (grid rule: closest value in log, ties to the smaller); Task 3 P19.

### 3. Exposure gate for E3b (OD-44; CONFLICT-1)

**Question.** E3b (the grouping experiment) runs for a model only if its Spanish exposure at k = 4 is high enough. Does the point estimate decide alone, or does a zone around 10% need a default?
**Options.** (a) The point estimate decides; no zone (Task 1 P9). (b) E3b runs unless the upper 95% bound is below 10% (Task 3 P22).
**Recommendation.** The proposals disagree. Task 1 recommends (a), which the pilot cannot move. Task 3 recommends (b), which follows your D5 literally ("the human zone gets a default").
**Impact.** About 11–18 L4-hours per model, depending on whether E3b runs.
**Pointers.** Task 1 P9; Task 3 P22; `shells.md` T3a.2 uses (a) as its default and states (b) as the alternative.

### 4. Floor gate for the dLLMs (OD-33)

**Question.** The floor gate stops a model from entering E3 if its Spanish score is below half its AR's. Use point estimates on the main runs? Delete its MMLU-ProX clause (below 15%)?
**Recommendation.** Yes to both (Task 1 P10). The gate checks only MGSM, FLORES and IFEval, so the MMLU-ProX clause can never trigger.
**Impact.** None on cost.

### 5. Q2.3, part (i): per-language speed (OD-68; CONFLICT-2)

**Question.** The decided Q2.3 asks whether the dLLM is faster per item, and whether its speed-up is smaller in Spanish. Should the first part be a decision with its own family of 12 comparisons, or stay descriptive?
**Options.** (a) Decision, own family (Task 1 P18). (b) Descriptive. The Spanish-vs-English interaction stays primary (OD-35) either way.
**Recommendation.** (a). A decided part of a question with no rule has no decision value.
**Impact.** One more family and SDE row. No cost change.
**Pointers.** Task 1 P18; OD-35, OD-68.

### 6. The guard for quality harm (OD-52)

**Question.** (a) If the guard is "not shown" (the 90% range straddles −δ), may the word-aware planner be adopted, with no quality claim? (b) Is the guard's reach one-sided and unadjusted, or Holm-adjusted over four comparisons?
**Recommendation.** (a) Not adopted. No proposal recommends adoption; "not shown" does not show the guard holds (Task 4's suggestion). (b) Unadjusted, because the guard is outside the Holm family of the main effect (Task 1 P4, Task 3 P15).
**Impact.** With Holm, IFEval's guard reads "depends", not "can decide". No cost change.
**Pointers.** Task 1 P4; Task 3 P15 (merged into OD-52).

### 7. Significance level for Q3a.4 (OD-48)

**Question.** When the top planner is compared with each other planner, is the threshold 0.025 divided by 5, or 0.025 undivided?
**Recommendation.** Divided (Task 1 P6). In its simulation (assumed model, tied planners), the false "unique best" rate was 1.15% with the division and 4.9% without, for two planners.
**Impact.** "Unique best" becomes harder to claim. No runs.

### 8. Re-selection in the Q3a.5 regret (OD-83)

**Question.** The regret (Spanish score lost by using the English-chosen planner) re-picks the best planner in every resample, so it can never be negative. Fix it from the full sample, as your D4 does for Q3a.4?
**Options.** (a) Keep re-selection (Task 1 E23). (b) Fix from the full sample (Task 3 P35 flags it).
**Recommendation.** (b). The "carries over" label depends on it, and Task 1 did not analyze it.
**Impact.** The Q3a.5 labels. No runs.

### 9. Correlation for the planning power (OD-75; CONFLICT-4)

**Question.** The planning calculation for paired comparisons assumes a correlation between the two arms. Use 0.3–0.5 (the spec's statement, consistent with its DiD rows) or 0 (conservative)?
**Recommendation.** 0.3–0.5 as the main value, with 0 as a sensitivity. Task 3 P17 notes the choice changes two verdicts.
**Impact.** Planning labels only: Q3b.3 moves between "can decide" and "depends"; Q2.8 MMLU-ProX becomes "cannot decide" at 0. No runs.
**Pointers.** Task 1 P26; Task 3 P17.

### 10. Seed for Dream's timing (OD-34)

**Question.** Dream is timed with seed 0 only, while the decided design uses two seeds for quality. Keep one seed for timing?
**Recommendation.** Seed 0 only (Task 3 P9, argued from the code). That one seed is enough for timing is a hypothesis, not measured.
**Impact.** Both seeds would roughly double the Dream timing rows. It narrows "2 seeds" to quality only.

### 11. Forced-length timing for F2.3 (OD-84)

**Question.** Include timing at forced output lengths of 128, 256 and 512 tokens (batch 1)? It is not in the 721-hour base.
**Options.** Include at 100 items per language (about 19 h); at 50 (about 10 h); or drop.
**Recommendation.** Left to you (Task 3 P12). The 512 point overlaps Q2.4's batch-1 runs.
**Impact.** +19 h or +10 h.

### 12. Kernel share: sum or union (OD-88)

**Question.** The decided wording of Q2.6 adds GPU kernel durations; if kernels overlap, time is counted twice. Keep the sum and record the overlap, or use the union?
**Recommendation.** Keep the sum (Task 2 P16). Switch only if one profile of the L4 loop shows the overlap is material.
**Impact.** The Q2.6 label (passes, borderline, overhead-bound).

### 13. Token count for words per second (OD-89)

**Question.** Should tokens per word come from a canonical re-tokenization of the output text (one rule for every model) or from the tokens the model generated?
**Recommendation.** Canonical, for comparability, with the gap reported as a diagnostic (Task 2 P3).
**Impact.** Q2.4 and the Q0.1 table.

### 14. Q2.4's numerator (OD-37; CONFLICT-3)

**Question.** The decided numerator counts the words of the forced-length output. Task 1's outcome text counts only words before each item's first end-of-text token, while its summary keeps the decided numerator. Which is primary?
**Options.** (a) Decided numerator primary; pre-end count as sensitivity (Task 1's summary). (b) Pre-end count primary (Task 1's outcome text).
**Recommendation.** (a): it is the decided item, and both proposals' summaries agree. Task 1's text must be corrected in phase 2.
**Impact.** The Q2.4 crossover values.

### 15. Two warning flags (OD-73)

**Question.** Add two warnings that change no label: a truncation gap of 5 points or more between dLLM and AR, and an MMLU-ProX answer-extraction gap of 5 points or more?
**Recommendation.** Add both (Task 1 P23, P24). They cost nothing.
**Impact.** None on cost.

### 16. LLaDA's tokens per word (OD-90)

**Question.** The measured LLaDA tokens per word (1.771 Spanish, 1.073 English) differ from `decisions/04` §2 (1.92 and 1.26). Which values does the spec cite?
**Options.** (a) Measured values, with an erratum for `decisions/04` §2, as for the review's other errata. (b) Decided values.
**Recommendation.** (a) (Task 4's suggestion). The measured values come from the project's own tokenizer run.
**Impact.** The Q0.1 table and every LLaDA per-word comparison.

### 17. Deviation-log wording (OD-91, OD-18, OD-14)

**Question.** (a) The Claude run's isolation was incomplete and it had two attempts: how is that worded? (b) Is LLaDA's pure-diffusion setting a reason for its scoring choice? (c) The harness applies top-k 50 to Dream, which is not decided: keep it or drop it?
**Recommendation.** Task 5's replacement rows for (a) and (b). For (c), keep top-k 50 as a labelled harness default (Task 4's suggestion).
**Impact.** Wording only.

### 18. Five unlabelled items in `decisions/03` (OD-46, OD-77 to OD-80)

**Question.** Confirm or change each: (a) LLaDA's E3a-2 "if budget allows" (53 h if run); (b) porting the Fast-dLLM v1 KV cache to LLaDA and Dream is out of scope; (c) Dream and Nemotron are tier 2 for E3; (d) the excluded-model list; (e) the optional HF continuous-batching AR curve (not costed).
**Recommendation.** Label each [proposed] until you confirm. No cost change now.
**Impact.** (a) and (e) are budget items; (c) sets the E3 scope.
**Pointers.** Task 3 P8; `decisions/03` §1, §2, §4.

### 19. Planner names (OD-81)

**Question.** Three names are in use for the top-k count rule. ADR-0001 defines `top-k` as fixed k = L/N, scheduled. The code's `TopK` is fixed k per step. The harness's `top-k-schedule` follows a block schedule. Which names do the spec and results use?
**Options.** (a) The `results-schema.md` names, with `published-only` for planners whose count rule is unmapped. (b) A new ADR, only if you agree; AGENTS.md reserves ADRs for humans.
**Recommendation.** (a) now, with the clash written into the spec.
**Impact.** Every table and column that names a planner.
**Pointers.** Task 3 P34; Task 2 P20; `vault/40-decisions/ADR-0001-planner-naming.md:36`; `count.py:16`, `:58`, `:164`.

### 20. Ordering rule as a third axis (OD-82)

**Question.** Does the ordering rule (confidence, low-confidence, entropy or random) count as a planner dimension beside count and grouping?
**Recommendation.** Yes, as its own column and marker (Task 2 P20, Task 3 P34). No cost change.

### 21. Families of DUS, SetCommit and PARD (OD-45)

**Question.** Which grouping family, if any, do DUS, SetCommit and PARD belong to? The papers do not say, and AGENTS.md requires checking first.
**Options.** (a) Mark them `published-only` until checked. (b) Assign families now.
**Recommendation.** (a) (Task 2 and Task 3 defaults).
**Impact.** The planner rows of E3a and E3b.
**Pointers.** Task 3 P4, P34; Task 5 X14.

### 22. Deferred: extra runs and budget cuts (OD-17, OD-80, OD-85; `open-decisions.md` §4)

**Question.** Three items would add or change runs, so they wait for the cut discussion: the union stop-set run for the shared Qwen AR (OD-17); the HF continuous-batching curve (OD-80); and where the Dream batch sweep stops (OD-85: 4.2 h to batch 4, 9.0 h to batch 8, 18.7 h to batch 16, linear rule). The cut list X1–X19 also waits. The base is 721 h; with optional items 729–774 h, against about 260–280 h available.
**Recommendation.** Defer, as you asked. X10 (Q2.3 on 100-item subsamples) saves 37 h but leaves Q2.3 unable to decide.
**Impact.** The whole budget.
**Pointers.** Task 3 §3 and P18; `open-decisions.md` §4.

### 23. Schema columns and a dataset label (OD-93, OD-92)

**Question.** (a) Task 1 asks for columns that Task 2's schema does not define (run index, order seed, memory clock, power state, words before EOS). Add all, or only what the shells need? (b) `es-handwritten-v1.jsonl` labels its source "hand-written", but its author is Claude Code. Relabel?
**Recommendation.** (a) Only what the shells need; Task 2 decides which become columns (timing order and clocks already exist). (b) Relabel (Task 5 X16).
**Impact.** The shared schema, which needs one human review (OD-65).
