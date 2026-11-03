# Proposal task 1: `spec-final/preregistration.md` (phase 1, 2026-11-02)

**Covers:** `spec-final/preregistration.md` only. Read-only analysis; nothing in `spec-claude/`, `spec-final/`, `decisions/` or any other file was edited. Not committed.

**Handles:** D2, D3, D4, D5 (Ciro's decisions); R2 B3, M1, M3, M6, M7, M8; R2 minors (guard reach, ρ, MMLU-ProX clause, pilot stop rule, ≤ vs <, t vs z, SDE recomputations); R1 minor (Yes wording vs `spec.md:173`); design threats T1–T7 (named DT1–DT7 here, to keep the shells' T-series apart).

**Status of the file:** every edit below was applied to a scratch copy in order. Each old text occurs exactly once at the moment it is applied (42 of 42). The scratch result has 310 lines against 236 (`scratchpad/preregistration.patched.md`, not committed). The old texts are pulled from the file by code, not retyped, so they match byte for byte.

**Labels in this proposal:** the simulations are measured by us on an assumed model (the variance assumptions of `spec.md` §2.8 and the paired Gaussian model in §3). Values from the file's own assumptions are computed, not measured. Nothing here is from data.

## 0. Summary for the orchestrator

- Verdicts: 25 accept (row 28 with corrected values), 5 modify (rows 6, 10, 18, 20, 21), 0 reject outright.
- Priorities: 19 A (the file is wrong or incomplete without the change), 11 B.
- **Needs Ciro** (rows 4, 6, 8, 9, 10, 11, 18, 23, 24): OD-70 (adoption under "not shown", row 4); the Q3a.4 per-comparison α, 0.025/m or 0.025 unadjusted (row 6); the pilot-settable list, the E3a-2 grid and the budget priority order (row 8); the exposure default, point estimate with main k = 4 inputs (row 9); the floor-gate input and the deletion of the MMLU-ProX clause (row 10); the pilot hold-out and X14 (row 11); Q2.3 part (i) as a decision with m = 12 (row 18); the 5 pp truncation and MMLU-extraction flags (rows 23, 24).
- **Rejected findings:** none is rejected outright. Three reviewer proposals are not adopted as written: the D4 literal test (selection bias, row 6); the T2 co-primary (row 20); the R2 claim that the pilot yields the gate inputs (the pilot only previews them, rows 9–10). A basic-bootstrap variant of the Q3a.5 rule was tested by simulation and not adopted (row 16).
- **Not checked:** the R2 "Minor" SDE table (not in the repository); no timing, pilot or Nemotron data.
- - **ID collision (blocks the phase-2 merge):** the new IDs OD-68 to OD-82 are PROVISIONAL. `task3-spec.md` uses OD-68, OD-70 to OD-75 and OD-80 for other items (checked by grep), and `task2-results-schema.md` cites OD-68 as assigned by Task 4. The meaning of each clash must be checked by the orchestrator; nothing here was renumbered. The reviewer's T1–T7 appear here as DT1–DT7; other tasks may cite them by the T-name.

## 1. Changes (table)

| # | Review ID | Verdict | Priority | Needs Ciro? | Summary |
|---|---|---|---|---|---|
| P1 | D2; R2 M1 | accept | A | no | §2.2 becomes one precedence table: Inside (unadjusted CI90) first, then Holm-adjusted Yes, Reverse, Inconclusive; CIs labelled unadjusted; open-interval margins. |
| P2 | D2 | accept | A | no | Removes the override of "No" by a planning label (§2.2 line 32 and §8's last bullet). The planning verdict is a caveat printed beside the label. |
| P3 | D2; R2 minor SDE checks | accept | A | no | The primary "No" reach is the unadjusted CI90 reach, 2.93 × SD/√n. The Holm-TOST reach becomes a sensitivity column. The provisional SDE table is regenerated and its errors are corrected. |
| P4 | D3; R2 B2, R2 minor (guard reach) | accept | A | yes | Q3b.1 guard becomes three states per guard benchmark (passed / harm shown / not shown) on the 5th and 95th percentiles, unadjusted, combined across guards; the guard reach is unadjusted. Adoption under "not shown" needs Ciro. |
| P5 | D3 (other checks) | accept | B | no | Checks every other non-inferiority-like rule. Q2.6 keeps its CI95 bar by design and says so; the Q2.1 floor is stated as a point-estimate gate; the Q3a.3 rule is point-estimate (row 9). No other test needs the three-state logic. |
| P6 | D4; R2 M5 | modify | A | yes | Q3a.4: top planner fixed once from the full sample (as D4); each other planner tested with one-sided α = 0.025/m (m = 5, the Holm family of §6); "unique best" only if every planner is top-ahead. Literal D4 (one-sided 1.645, same data) is rejected. The family contradiction (m = number of planners vs m = 5 in the SDE table) is resolved. |
| P7 | D5 | accept | A | no | The file is frozen at approval, before the pilot. The approval line in the header is the gate for the pilot GPU job. The only pilot-settable values are listed in §7. |
| P8 | D5; R2 minor (pilot stop rule) | accept | A | yes | §7 is rewritten so that every pilot-settable value follows a fixed rule: budget cuts use pilot timing and SD only (priority order approved with the file); the E3a-2 calibration uses a grid fixed before the pilot with a "closest in log" rule and a tie rule (replaces "near"); the pilot stop rule uses Spanish, like the floor gate; the AR parity result is reported without changing labels. |
| P9 | D5 | accept | A | yes | Exposure gate (Q3a.3): the point estimate decides (E3b runs iff Ê ≥ 10%); the CI is printed and changes nothing; there is no human zone. The decisive input is the main-run k = 4 cells V2-k4 and LL-k4; τ = 0.9 stays descriptive. |
| P10 | D5; R2 minor (MMLU-ProX clause) | modify | A | yes | The floor gate uses point estimates and main-run inputs. Its MMLU-ProX chance clause is deleted: the gate is checked only on the E3 benchmarks, so the clause can never take effect. |
| P11 | D5 | accept | A | yes | Pilot hold-out is the default fixed at approval (§5.8). X14 (do not hold out) is available only before the pilot, not after it. |
| P12 | R2 B3 (per-question labels); R1 minor (Yes wording) | accept | A | no | Each question line now names θ, its Yes side and δ and points to §2.2. The Yes definition is no longer restated with "mean > 0" (which skipped the Holm test). |
| P13 | R2 B3 (Q3b.2) | accept | A | no | Q3b.2 branches become one ordered, exhaustive table. The old labels could co-occur ("No (adjacency)" with "Yes", and both "No" branches). |
| P14 | R2 B3 (Q2.4); R2 minor (≤ vs <) | accept | A | no | Q2.4 labels use open intervals and are exclusive by the sign of R̂_B and the CI. |
| P15 | R2 M3 | accept | A | no | Each question gets a named variance source (§4.2). Pooled ratios and corpus metrics take the SD from the bootstrap SE. The √ error in the recomputation rule is fixed. |
| P16 | R2 M6 | accept | A | no | Q3a.5 defines the English cost level by the same top-k anchor cells (k = 2 and 4), keeps the percentile rule and makes its labels exclusive. Its sizing is given by simulation. |
| P17 | R2 M7 | accept | A | no | Dream's corpus metrics (FLORES chrF++, pooled broken-word rate) sum the per-sentence sufficient statistics of both seeds before the corpus statistic. Item-level scores still average the two seeds. |
| P18 | R2 M8 | modify | A | yes | Q2.3 part (i) (per-language speed) is kept as a decision with its own family, m = 12 (16 with Nemotron), and its SDE row is added. The alternative (drop the decision value) would remove part of a decided question. |
| P19 | T1 | accept | B | no | Full-canvas pairs (LL, DR): Q2.3 time is set by the cap and k. A preregistered expectation, with an adjusted G reported beside G. No label change. |
| P20 | T2 | modify | B | no | T2 is a preregistered secondary for Q2.2 (log(1 / content TPF) contrast), not a co-primary. The decided primary stays forwards per problem. |
| P21 | T3 | modify | B | no | Q2.4 keeps the decided numerator (forced-length tokens ÷ tokens per word, equal compute per item for both sides). The share of tokens after each item's first EOS is reported per cell (DT3), and pre-EOS words/s is a sensitivity row beside it. |
| P22 | T4 | accept | B | no | Timed runs are interleaved in a seeded random order, with clocks, temperature, power state, run index and order seed recorded. A flag for clocks below 95% of the session maximum; no exclusions. |
| P23 | T5 | accept | B | yes | Truncation-imbalance flag at 5 pp. The primary label does not change; the §5.2 sensitivity is printed beside it. |
| P24 | T6 | accept | B | yes | MMLU-ProX extraction-asymmetry flag at 5 pp; the symmetric regex is printed beside the lm-eval primary. |
| P25 | T7 | accept | B | no | Leading whitespace is stripped before the FLORES newline cut. |
| P26 | R2 minor (consistent ρ) | accept | B | no | The Q3b.3 SD uses the same ρ = 0.3–0.5 as the DiD rows (not ρ = 0). Its SDE values fall (MGSM 0.42–1.00, FLORES 0.42–0.99, IFEval 0.29–0.68). |
| P27 | R2 minor (t vs z) | accept | B | no | The Q2.4 interval uses the Welch t on log throughput, and its SDE uses t(18): 2.7–6.9% (z gave 2.5–6.5%). |
| P28 | R2 minor (SDE recomputations) | accept | A | no | The SDE values that the file states were recomputed from the stated assumptions. All values reproduce to ±0.1 except those listed in evidence; they are corrected in the new table. |
| P29 | R2 M1 ("95% CI (Holm)"); R1 minor (Yes wording) | accept | A | no | The phrase "95% CI (Holm)" is removed from `preregistration.md`. Displayed CIs are unadjusted. The outside file that still uses it is listed. |
| P30 | R2 minor (≤ vs <) | accept | B | no | Every containment test uses the open interval (−δ, +δ). |


## 2. Changes, one section each

### P1 (D2; R2 M1): accept, priority A, needs Ciro: no

**Summary.** §2.2 becomes one precedence table: Inside (unadjusted CI90) first, then Holm-adjusted Yes, Reverse, Inconclusive; CIs labelled unadjusted; open-interval margins.

**Evidence checked.**

- `preregistration.md:26–33` (old): the Yes rule says "equivalently the Holm-level CI excludes 0". That is not an equivalence. Holm's step-down rejections are not the same as a Bonferroni-level CI excluding 0, so the sentence is wrong in general [hypothesis: standard multiple-testing result, not read in the folder].
- Line 32 says a cannot-decide question "is never reported as 'No'". That overrides the decided rule (`decisions/02` §3: "No" = CI90 inside ±δ) and is removed (row 2).
- Line 33 writes "|mean log ratio| < log 1.10", while `spec.md:178` writes "≤". A test of whether the CI lies inside the margin is a containment test, not a test of the mean. The open interval (−δ, +δ) is used everywhere.

**Exact edit** (edit IDs: E05; old text is quoted from `spec-final/preregistration.md`).

**E05: §2.2: intervals, Holm, one precedence table, planning caveat, open-interval margins (D2, R2 B3, R2 M1, R2 minor)**

Old (exact, from `spec-final/preregistration.md`):

````text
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
````

New:

````text
- Intervals: CI95 = percentile 95% CI and CI90 = percentile 90% CI, both unadjusted. A displayed interval is labelled "unadjusted". A Bonferroni 95% interval (level 1 − 0.05/m) may be shown beside it; it is never used for a label [R2 M1].
- Bootstrap p-value (two-sided) = 2 × min(share of resampled estimates ≤ 0, share ≥ 0), floored at 1/10,000 [proposed, OD-28]. Holm-adjusted p-values are computed within each question's family (§6). Every "Yes" and "Reverse" uses them.
- **Label precedence, one table for every question** [decided directions; order proposed, OD-28; R2 B3]. For an estimate θ with a stated "Yes" side and margin δ, define:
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
````

**Cross-file effects.** `spec.md` §2.7 (lines 168–178): replace the label bullets with a pointer to this table; change "≤ log 1.10" (line 178) and "|mean log ratio| ≤ 0.0953" (line 311).

### P2 (D2): accept, priority A, needs Ciro: no

**Summary.** Removes the override of "No" by a planning label (§2.2 line 32 and §8's last bullet). The planning verdict is a caveat printed beside the label.

**Evidence checked.**

- D2 (`reviews/…-spec-claude-review.md` §1): "cannot decide at this n" is a planning label that never overrides an observed result.
- `preregistration.md` §8 (old) made every cannot-decide row exploratory, which overrides the result indirectly. Removed in E41.
- `spec.md` line 248 (§2.8 rule 5) says the same as the old §8 bullet and needs the same change.

**Exact edit** (edit IDs: E41, E05; old text is quoted from `spec-final/preregistration.md`).

**E41: §8: planning labels never make a result exploratory (D2)**

Old (exact, from `spec-final/preregistration.md`):

````text
- Any question × benchmark labelled "cannot decide at this n".
````

New:

````text
- Planning labels ("cannot decide at this n") never make a result exploratory. They are printed beside the observed label (§2.2).
````

**E05** is the same edit as shown under an earlier row; it is not repeated.

**Cross-file effects.** `spec.md` §2.8 rule 5 (line 248); `shells.md:5` (the decision-label list includes `cannot decide at this n`; move it to a separate planning column); `results-schema.md` needs a separate planning column (check for an existing name first).

### P3 (D2; R2 minor SDE checks): accept, priority A, needs Ciro: no

**Summary.** The primary "No" reach is the unadjusted CI90 reach, 2.93 × SD/√n. The Holm-TOST reach becomes a sensitivity column. The provisional SDE table is regenerated and its errors are corrected.

**Evidence checked.**

- The old "Equivalence reach (Holm)" column uses the Holm-TOST formula, but the decided primary "No" rule (D2) is the unadjusted CI90. Its reach is (z₀.₉₅ + z₀.₉₀) × SD/√n = 2.926 × SD/√n [computed: `sde_extra.py`, `sde_check.py`; standard two-one-sided-test formula, checked numerically].
- Consequence: Q2.1 MMLU-ProX "No" reach becomes 4.7–7.8 pp (was 5.9–9.8 pp). This does not change the planning verdict, which is on the Holm SDE.
- All values in the new table were recomputed in Python (`make_table.py`) from the assumed SDs of `spec.md` §2.8. Corrections are in row 28.

**Exact edit** (edit IDs: E31, E32; old text is quoted from `spec-final/preregistration.md`).

**E31: §4 formula: primary No reach (unadjusted CI90), Holm-TOST sensitivity, guard reach, planning-only verdict (D2)**

Old (exact, from `spec-final/preregistration.md`):

````text
**Formula** [proposed, OD-29]: SDE = (z₁₋₀.₀₅/(2m) + z₀.₈₀) × SD / √n (two-sided α = 0.05, power 0.80, m = Holm family size, worst case). Equivalence reach (narrower reading, [proposed]): the margin at which a true zero effect gives "No" with 80% power, (z₁₋₀.₀₅/m + z₀.₉₀) × SD / √n. Non-inferiority reach (guards): (z₁₋₀.₀₅/m + z₀.₈₀) × SD / √n, one-sided. Verdict: SDE (Holm) > δ → "cannot decide at this n".
````

New:

````text
**Formula** [proposed, OD-29]: SDE = (z₁₋α/(2m) + z₀.₈₀) × SD / √n, with α = 0.05 two-sided, power 0.80, m = the Holm family size (worst case, first step). Three reaches, with the same SD and n:
- **"No" reach, primary** (unadjusted CI90, §2.2): (z₀.₉₅ + z₀.₉₀) × SD / √n = 2.93 × SD / √n. This is the margin at which a true zero effect gives "No" with 80% power.
- **"No" reach, sensitivity** (Holm-TOST, OD-61): (z₁₋₀.₀₅/m + z₀.₉₀) × SD / √n.
- **Guard reach, Q3b.1** (5th percentile, unadjusted): (z₀.₉₅ + z₀.₈₀) × SD / √n = 2.49 × SD / √n.

**Planning verdict** (a caveat, never a label; D2): SDE (Holm) above δ over the whole SD range → "cannot decide at this n"; SDE (Holm) at or below δ at the upper end → "can decide"; otherwise "depends on the variance". It is printed beside the observed label and changes no label.
````

**E32: §4 provisional SDE table regenerated: unadjusted No reach, Holm-TOST sensitivity, corrected values (D2, R2 minor SDE checks)**

Old (exact, from `spec-final/preregistration.md`):

````text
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
````

New:

````text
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
| Q3a.4 MGSM (top vs j) | 250 (200) | 5 | 6.8 pp–10.8 pp (7.6 pp–12.1 pp) | 5.8 pp–9.3 pp | 7.2 pp–11.4 pp | 5 pp | cannot decide at this n |
| Q3a.4 FLORES (top vs j) | 1012 (962) | 5 | 0.43–0.86 (0.44–0.88) | 0.37–0.74 | 0.45–0.91 | 2 chrF++ | can decide |
| Q3a.4 IFEval (top vs j) | 541 (491) | 5 | 4.6 pp–7.3 pp (4.9 pp–7.7 pp) | 4.0 pp–6.3 pp | 4.9 pp–7.8 pp | 5 pp | depends on the variance |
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

Not in the table: the Q2.4 batch row, which uses the Welch t(18) instead of z (10 vs 10 runs, CV 2–5% per run [hypothesis]): SDE 2.7–6.9% (z gave 2.5–6.5%); verdict "can decide" per batch size. The Q3b.1 guard row, one-sided and unadjusted, at n = 250 / 541 / 1012: MGSM 3.5–6.1 pp (depends on the variance), IFEval 2.4–4.1 pp (can decide), FLORES 0.23–0.47 chrF++ (can decide). The Q3b.3 MGSM upper end is 1.00 (can decide, at the boundary).
````

**Cross-file effects.** `spec.md` §2.8 table (lines 204–240) must be regenerated from the same script or the same numbers.

### P4 (D3; R2 B2, R2 minor (guard reach)): accept, priority A, needs Ciro: yes

**Summary.** Q3b.1 guard becomes three states per guard benchmark (passed / harm shown / not shown) on the 5th and 95th percentiles, unadjusted, combined across guards; the guard reach is unadjusted. Adoption under "not shown" needs Ciro.

**Evidence checked.**

- D3 (decided): the three outcomes. The old text (`preregistration.md:117–118`) merged harm and not-shown into "Yes, guard failed".
- Reach of the guard (`preregistration.md:168` old, Holm m = 4 with one-sided z₀.₉₈₇₅): the guard is one one-sided check per benchmark and is not part of the Holm family of Δ, so the unadjusted reach is correct: (z₀.₉₅ + z₀.₈₀) × SD/√n = 2.49 × SD/√n. Values: MGSM 3.5–6.1 pp (was 4.4–7.6), IFEval 2.4–4.1 pp (was 3.0–5.1; now "can decide"), FLORES 0.23–0.47 chrF++ (was 0.29–0.58). The reviewer's "IFEval becomes can decide" is confirmed.
- D3 does not say whether a "not shown" result can be adopted. Not invented here; marked needs Ciro (OD-70).

**Exact edit** (edit IDs: E26, E27, E32; old text is quoted from `spec-final/preregistration.md`).

**E26: Q3b.1 guard: three states, unadjusted, combined across guards (D3, R2 minor)**

Old (exact, from `spec-final/preregistration.md`):

````text
- **Guard** [proposed, OD-52]: on each of the model's guard benchmarks, the one-sided 95% lower bound (5th percentile) of score(`one-per-word`) − score(`co-reveal`) > −δ_score (−5 pp; −2 chrF++).
````

New:

````text
- **Guard** [proposed, OD-52; three states, D3]: for each guard benchmark, take the 5th and 95th percentiles of score(`one-per-word`) − score(`co-reveal`). Each guard benchmark is its own check, unadjusted by Holm. Per benchmark: **passed** if the 5th percentile > −δ_score; **harm shown** if the 95th percentile < −δ_score; **not shown** otherwise (the interval straddles −δ_score). Across the model's guard benchmarks: harm shown on any benchmark → harm shown; passed on all → passed; otherwise → not shown. δ_score = 5 pp (MGSM, IFEval) and 2 chrF++ (FLORES).
````

**E27: Q3b.1 labels: guard states attached to Yes (D3)**

Old (exact, from `spec-final/preregistration.md`):

````text
- **Yes:** Δ < 0 after Holm **and** the guard holds on every guard benchmark of that model. **Yes, guard failed:** Δ < 0 after Holm and the guard fails (not adopted). **No:** CI90 of Δ ⊂ ±1. **Reverse:** Δ > 0. **Inconclusive:** otherwise.
````

New:

````text
- **Labels** (Δ = BW(`one-per-word`) − BW(`co-reveal`), Yes side negative, δ = 1; §2.2 precedence, with the guard state attached to the Yes row):
  1. Inside (CI90 of Δ ⊂ (−1, +1)): "No", or "No (effect below δ)" by §2.2. The guard is not evaluated.
  2. Yes and guard passed: "Yes, guard passed" (adoption candidate).
  3. Yes and guard harm shown: "Yes, quality harm shown" (not adopted).
  4. Yes and guard not shown: "Yes, quality not shown either way" (no quality claim, no cost claim). Whether this may be adopted is not decided by D3: **needs Ciro** (OD-70).
  5. Reverse: "Reverse".
  6. Otherwise: "Inconclusive".
````

**E32** is the same edit as shown under an earlier row; it is not repeated.

**Cross-file effects.** `spec.md` §6.0 / Q3b.1 (lines 498–506): "guard failed" wording and the Holm reach; `shells.md:289` (Yes/No labels for Q3b.1).

### P5 (D3 (other checks)): accept, priority B, needs Ciro: no

**Summary.** Checks every other non-inferiority-like rule. Q2.6 keeps its CI95 bar by design and says so; the Q2.1 floor is stated as a point-estimate gate; the Q3a.3 rule is point-estimate (row 9). No other test needs the three-state logic.

**Evidence checked.**

- Q2.6 (`preregistration.md:73`) already has three exhaustive labels (passes / overhead-bound / borderline) on the CI95. It is a measurement-validity bar, not a non-inferiority test, so it keeps the two-sided 95% level. The difference from the guard is now stated.
- Q2.1 floor (`preregistration.md:45`) compares point estimates with fixed ratios and is not a test; the sentence says so (E08).
- Q2.4 labels (`preregistration.md:66`) are already four-way; the exclusivity problem is in row 14.

**Exact edit** (edit IDs: E08, E15; old text is quoted from `spec-final/preregistration.md`).

**E08: Q2.1 floor gate: point estimates, decisive inputs, MMLU-ProX clause (D3 scope, D5, R2 minor)**

Old (exact, from `spec-final/preregistration.md`):

````text
- **Gate (not a test):** floor [proposed, OD-33]: Spanish score of the dLLM at its primary point < 0.5 × its AR's Spanish score, or for MMLU-ProX < 15% (chance 10% + 5 pp), on that benchmark → that model does not enter E3 for that benchmark. Checked on MGSM, FLORES, IFEval as well (E3 benchmarks).
````

New:

````text
- **Gate (not a test; point estimates only):** floor [proposed, OD-33; value fixed before the pilot]: the dLLM's Spanish score at its primary point < 0.5 × its AR's Spanish score on that benchmark → that model does not enter E3 for that benchmark. The MMLU-ProX chance clause (< 15%) is dropped: the gate is checked on MGSM, FLORES and IFEval only (the E3 benchmarks), so MMLU-ProX never enters the gate and the clause cannot take effect [proposed, OD-73; R2 minor]. Checked on MGSM, FLORES and IFEval (E3 benchmarks). Decisive input: the main-run E2 quality cells on non-pilot items; pilot values are previews only (§7).
````

**E15: Q2.6 bar: two-sided CI95 by design, not a non-inferiority test (D3 scope)**

Old (exact, from `spec-final/preregistration.md`):

````text
- **Rule** [bar proposed 70%, OD-40]: "passes" if the CI95 lower bound ≥ 0.70; "overhead-bound" if the CI95 upper bound < 0.70; "borderline" otherwise.
````

New:

````text
- **Rule** [bar proposed 70%, OD-40]: "passes" if the CI95 lower bound ≥ 0.70; "overhead-bound" if the CI95 upper bound < 0.70; "borderline" otherwise. The CI95 here is the two-sided 95% percentile interval, by design: this is a measurement-validity bar, not a non-inferiority test. The Q3b.1 guard uses the 5th and 95th percentiles (D3). The three labels are exclusive and exhaustive by construction.
````

**Cross-file effects.** `spec.md` Q2.1 gate line (296) and Q2.6 line (369): add the same statements.

### P6 (D4; R2 M5): modify, priority A, needs Ciro: yes

**Summary.** Q3a.4: top planner fixed once from the full sample (as D4); each other planner tested with one-sided α = 0.025/m (m = 5, the Holm family of §6); "unique best" only if every planner is top-ahead. Literal D4 (one-sided 1.645, same data) is rejected. The family contradiction (m = number of planners vs m = 5 in the SDE table) is resolved.

**Evidence checked.**

- Simulation (§3.1 below, measured, tied planners, n = 250): the literal fixed-top rule with a one-sided 1.645 per planner gives a false "unique best" rate of 10.2% for K = 2 planners, 4.1% for K = 3 and 1.1% for K = 6. The K = 2 value is about twice the nominal 5%, which is the expected selection effect when the top planner is chosen from the same data.
- With α = 0.025/5 (z = 2.576, as in the decided Holm over model × benchmark): 1.15% for K = 2, 0.15% for K = 3, 0.05% for K = 4 (§3.2). Without the family correction (α = 0.025, z = 1.96): 4.9% for K = 2, 1.6% for K = 3 (§3.2). The correction is kept.
- An all-pairs max-|z| test (Tukey-type, not Hsu's MCB; §3.1 second column) is also valid but much more conservative (0.3% at K = 3, 0% at K = 6). Not proposed; Hsu's MCB was not read (not in the folder) and is not cited as evidence.
- The sentence "Selection of the top planner is repeated in each resample" (old line 107) is removed, because re-selection forces every d_j ≥ 0. The §2.1 rule now has the exception (E03).
- The old line 108 says m = number of other planners. The SDE table uses m = 5. The table is right under the decided Holm family (model × benchmark). The SDE coefficient at m = 5 (z₀.₉₉₅ + z₀.₈₀ = 3.417) equals the one-sided 0.025/5 threshold, so the table rows do not change.

**Exact edit** (edit IDs: E03, E20, E21, E22; old text is quoted from `spec-final/preregistration.md`).

**E03: §2.1: selection exception for Q3a.4**

Old (exact, from `spec-final/preregistration.md`):

````text
- Any selection step inside an outcome (interpolation, choosing a best planner) is repeated inside every resample.
````

New:

````text
- Any selection step inside an outcome (interpolation, choosing a best planner, choosing the planners of Q3a.5) is repeated inside every resample. Exception: Q3a.4 fixes its top planner once, from the full-sample estimate (D4); its interpolation is still repeated inside every resample.
````

**E20: Q3a.4: no-reselection note; planners not reaching a level (D4)**

Old (exact, from `spec-final/preregistration.md`):

````text
- **Outcome:** at each cost level c (the Spanish forwards per output word of the model's top-k k = 2 and k = 4 cells), each planner's Spanish score interpolated linearly in log(forwards per word) between its neighbouring budget points; no extrapolation [proposed, OD-48].
````

New:

````text
- **Outcome:** at each cost level c (the Spanish forwards per output word of the model's top-k k = 2 and k = 4 cells), each planner's Spanish score interpolated linearly in log(forwards per word) between its neighbouring budget points; no extrapolation [proposed, OD-48]. A planner that does not reach a level has no label at that level.
````

**E21: Q3a.4 labels (D4, R2 M5)**

Old (exact, from `spec-final/preregistration.md`):

````text
- **Labels per level:** "unique best" if every Holm-adjusted test of d_j = score(top) − score(j) rejects 0; planner j "tied within δ" if CI90 of d_j ⊂ ±δ; otherwise "inconclusive" for j. Selection of the top planner is repeated in each resample.
````

New:

````text
- **Labels per level** [D4; OD-69]: the top planner is the argmax of the full-sample Spanish score at that level and is fixed; it is not re-selected in resamples. For each other planner j, d_j = score(top) − score(j), with interpolation repeated in every resample. For j, in this order: **tied within δ** if CI90 of d_j ⊂ (−δ, +δ) (unadjusted, as in §2.2); **top ahead** if the 0.5th percentile of the bootstrap distribution of d_j is above 0 (one-sided α = 0.025 / m, m = 5, which is the first Holm step, i.e. Bonferroni; conservative for the later steps); otherwise **inconclusive** for j. The level is **unique best** if every j is top ahead.
````

**E22: Q3a.4 family: m is the Holm family of §6, not the number of planners (D4 contradiction)**

Old (exact, from `spec-final/preregistration.md`):

````text
- **δ:** 5 pp / 2 chrF++. **Family:** the comparisons d_j at one level of one model × benchmark (m = number of other planners reaching the level).
````

New:

````text
- **δ:** 5 pp / 2 chrF++. **Family:** the Holm family of §6 (model × benchmark; tier 1, m = 5). Each per-planner test uses α = 0.025 / m, one-sided, and the SDE rows of §4 use the same m = 5. Fixing the top planner removes the re-selection artefact (under re-selection every d_j ≥ 0). Simulation under tied planners (`reviews/2026-11-02-proposals/task1-preregistration.md` §3; measured, assumed model): the false "unique best" rate is 1.15% for K = 2 planners, 0.15% for K = 3 and 0.05% for K = 4 at α = 0.025 / 5. Without the family correction (α = 0.025) it is 4.9% for K = 2, which is why the correction stays.
````

**Cross-file effects.** `spec.md` §5 Q3a.4 (lines 461–466): the "Holm-adjusted test" wording and "m = 5" family; `shells.md:250` ("Yes (a unique Spanish best)… (Holm)").

### P7 (D5): accept, priority A, needs Ciro: no

**Summary.** The file is frozen at approval, before the pilot. The approval line in the header is the gate for the pilot GPU job. The only pilot-settable values are listed in §7.

**Evidence checked.**

- D5 (decided): freeze and record the SHA before the pilot. The freeze itself is decided; this row only makes it mechanical.
- Old §1 (line 11) allowed changes until main-run data is seen, which is after the pilot. That leaves the pilot free to set gates.

**Exact edit** (edit IDs: E01, E02; old text is quoted from `spec-final/preregistration.md`).

**E01: header: approval gate**

Old (exact, from `spec-final/preregistration.md`):

````text
> - **Approval:** approved by: ______ on: ______ (git SHA of this file at approval: ______).
````

New:

````text
> - **Approval:** approved by: ______ on: ______ (git SHA of this file at approval: ______). The pilot GPU job is blocked until this line is filled in (D5).
````

**E02: §1: frozen before the pilot**

Old (exact, from `spec-final/preregistration.md`):

````text
Nothing in this file may be changed after main-run data is seen, except through `deviation-log.md` Part 2.
````

New:

````text
This file is frozen at approval, before the pilot; the approval line in the header records the commit SHA. Nothing in it may change after approval except through `deviation-log.md` Part 2. The pilot starts only after the approval line is filled in. The only values the pilot may set are those listed in §7.
````

**Cross-file effects.** `deviation-log.md` Part 1 gets the freeze record (SHA) when approved. `spec.md` §13 H9 must list every OD-n marked [proposed] as a pre-pilot approval.

### P8 (D5; R2 minor (pilot stop rule)): accept, priority A, needs Ciro: yes

**Summary.** §7 is rewritten so that every pilot-settable value follows a fixed rule: budget cuts use pilot timing and SD only (priority order approved with the file); the E3a-2 calibration uses a grid fixed before the pilot with a "closest in log" rule and a tie rule (replaces "near"); the pilot stop rule uses Spanish, like the floor gate; the AR parity result is reported without changing labels.

**Evidence checked.**

- Old §7 items 2, 4, 7 and 8 let a human choose after the pilot ("choose budget cuts (human decision)"; "the pilot stops and a human decides"; "land near top-k k = 2, 4, 8", undefined).
- Old §7 item 4 says "below the Q2.1 floor in either language". The Q2.1 floor is defined on Spanish only (`preregistration.md:45`, old). The stop rule is changed to Spanish to match.
- Old §7 item 5 (MGSM cap) and item 6 (FLORES EOS) are fixed rules already; they are kept, with the "pooled over both directions" and "every cell" readings made explicit.
- The priority order is `spec.md` §12.3, marked [agent's call] (OD-5). It must be approved before the pilot, or a cut after the pilot would be a choice made on pilot data.

**Exact edit** (edit IDs: E40, E42; old text is quoted from `spec-final/preregistration.md`).

**E40: §7: the only pilot-settable values; fixed rules; budget cuts; stop rule in Spanish; gates decided on main cells (D5, R2 minor)**

Old (exact, from `spec-final/preregistration.md`):

````text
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
````

New:

````text
1. **Variance and planning SDE:** the pilot gives the SD inputs of §4.2. The SDE is a planning caveat only (D2). It never sets δ and never changes a label.
2. **Time per generation:** recompute the GPU-hours with `bench.py plan`. Budget cuts follow the priority order of `spec.md` §12.3, which is approved with this file (OD-74). A cut may use pilot timing and pilot SD, never pilot effect estimates. Each cut is written to `deviation-log.md` Part 2 before the affected main runs.
3. **Dream context fit:** tokenizer-only check of every item (MGSM-8 included).
4. **LLaDA and Dream at 2 and 4 tokens per step:** if MGSM accuracy at 2 tokens per step is below the Q2.1 floor **in Spanish** (the floor's language, §3 Q2.1), the pilot stops for that model, and its main runs wait for a decision recorded in `deviation-log.md` Part 2. Keeping the primary point is the no-deviation branch. Changing it is a post hoc deviation, and both versions are reported (§9) (OD-13).
5. **MGSM cap** [decided rule]: 384 if every Spanish pilot cell (each model that runs MGSM) has truncation at 384 below 1%; otherwise 512. Recorded as a dated addendum.
6. **LLaDA EOS suppression on FLORES:** run both settings on the 50 pilot sentences per direction, pooled over both directions. Choose the setting with the lower share of outputs shorter than 3 words (a validity criterion, not the score). On a tie, off. Recorded as a dated addendum.
7. **E3a-2 calibration** (fixed rule; OD-71): the planner parameters (τ, factor, EB γ, PARD k, DUS dilation) are chosen on the pilot items, pooled over es and en, from a grid fixed in the harness config before the pilot and listed in `deviation-log.md` Part 1. For each budget point with target T ∈ {top-k forwards per output word at k = 2, 4, 8} (pooled pilot values), take the grid point whose pilot mean forwards per output word is closest to T in |log|. A tie goes to the smaller parameter value. Recorded as a dated addendum before any E3a-2 main run.
8. **AR path parity:** on 10 pilot items per language, compare the greedy outputs of `QW-ar` and `LM-ar` through our loop with HF `generate`. Report the number of identical outputs in `deviation-log.md` Part 2 before E2. A mismatch is reported; it changes no label unless a human records a deviation.
9. **Broken-word τ_Z:** tuned on the development half of the human-labelled sheets, not on pilot outputs.
10. Pilot outputs are not used to test any hypothesis.
11. **Gates, fixed before the pilot** (OD-72, OD-73): the Q2.1 floor and the Q3a.3 exposure threshold are decided on the main-run cells named in §3. The Q2.6 bar is decided on its own profiling sample (OD-39), run before any speed claim. Pilot values are previews, reported in the addendum, and are never decisive inputs.
12. **Pilot hold-out:** the pilot is held out from every main analysis (OD-10; §5.8). X14 must be chosen before the pilot starts (OD-74).
13. **Pre-approved branches:** the Q2.8 drop (Nemotron gate fails), a model's exit from E3 by the floor gate, and an E3b run that does not start (Q3a.3) are fixed now. Each is logged with its date in `deviation-log.md` Part 2 when it happens (§9).
````

**E42: §9: pilot-settable values limited to §7**

Old (exact, from `spec-final/preregistration.md`):

````text
- Every deviation is written in `deviation-log.md` **Part 2** before the affected analysis is run, with: date, item, change, reason, and who approved it (a human).
````

New:

````text
- Every deviation is written in `deviation-log.md` **Part 2** before the affected analysis is run, with: date, item, change, reason, and who approved it (a human).
- Values that the pilot may set are those listed in §7 only. Any other pilot-based choice is a deviation.
````

**Cross-file effects.** `spec.md` §11.4 (line 671, "either language" and "a human decides"); §12.3 (lines 726–731): the priority order becomes approved (OD-74); `deviation-log.md` Part 1 lists the E3a-2 grid values.

### P9 (D5): accept, priority A, needs Ciro: yes

**Summary.** Exposure gate (Q3a.3): the point estimate decides (E3b runs iff Ê ≥ 10%); the CI is printed and changes nothing; there is no human zone. The decisive input is the main-run k = 4 cells V2-k4 and LL-k4; τ = 0.9 stays descriptive.

**Evidence checked.**

- D5: the human zone has no default. Old line 103: "otherwise a human decides".
- The decided wording is "If it is below a threshold fixed in advance, E3b does not run for that model" (`decisions/01` Q3a.3). Using the point estimate matches it.
- Inputs: the rule is stated for exposure at k = 4 (`spec.md` Q3a.3), so the decisive cells are V2-k4 and LL-k4 (and DR-k4, NM-k4 in tier 2). V2-t0.9 is reported as descriptive, as the spec says. The pilot scope (OD-12) also contains V2-k4 and LL-k4, so the rule names the main cells to keep the pilot from deciding.
- Alternative for Ciro (not proposed): run E3b unless the CI95 upper end is below 10%. That runs E3b in more cases at 11–18 L4-hours per model (`spec.md` §12, Q3a.3 cut row).

**Exact edit** (edit IDs: E19; old text is quoted from `spec-final/preregistration.md`).

**E19: Q3a.3 rule: point estimate decides; main-run inputs; no human zone (D5)**

Old (exact, from `spec-final/preregistration.md`):

````text
- **Rule** [threshold proposed 10%, OD-44]: E3b runs for the model if Ê ≥ 0.10; does not run if CI95 upper < 0.10; otherwise a human decides.
````

New:

````text
- **Rule** [threshold proposed 10%, OD-44; default proposed, OD-72, needs Ciro]: the point estimate Ê decides. E3b runs for the model if Ê ≥ 0.10 and does not run if Ê < 0.10. The 95% CI is printed beside Ê and changes nothing; there is no human zone. Decisive input: the main-run k = 4 cells V2-k4 and LL-k4 (and DR-k4, NM-k4 in tier 2) on non-pilot items. τ = 0.9 (V2-t0.9) is reported as descriptive, as in §3 Q3a.3. Pilot exposure is a preview only (§7). This follows the decided wording (`decisions/01` Q3a.3: "If it is below a threshold fixed in advance, E3b does not run for that model") with a single number that the pilot cannot influence.
````

**Cross-file effects.** `spec.md` Q3a.3 (lines 442–448): the rule and the human zone; `open-decisions.md` OD-44 becomes "decided default: point estimate" once approved.

### P10 (D5; R2 minor (MMLU-ProX clause)): modify, priority A, needs Ciro: yes

**Summary.** The floor gate uses point estimates and main-run inputs. Its MMLU-ProX chance clause is deleted: the gate is checked only on the E3 benchmarks, so the clause can never take effect.

**Evidence checked.**

- The gate is checked on MGSM, FLORES and IFEval only (`spec.md` Q2.1, line 296; `preregistration.md:45`). MMLU-ProX is not an E3 benchmark, so the clause "or (MMLU-ProX) < 15%" can never gate anything. That is the reason, and it is stronger than an algebraic one.
- Secondary note, no effect on the rule: if the AR's Spanish score is at least 30%, a dLLM below 15% is already below 0.5 × AR, so the chance clause would add nothing even on MMLU-ProX.
- The decisive input of the gate was not stated. The pilot covers E2 primary points (OD-12), so the pilot could decide E3 entry. The gate now uses the main E2 quality cells; pilot values are previews (§7 item 11).

**Exact edit** (edit IDs: E08; old text is quoted from `spec-final/preregistration.md`).

**E08** is the same edit as shown under an earlier row; it is not repeated.

**Cross-file effects.** `spec.md` Q2.1 gate (line 296) with the same text; `open-decisions.md` OD-33 and a new OD-73.

### P11 (D5): accept, priority A, needs Ciro: yes

**Summary.** Pilot hold-out is the default fixed at approval (§5.8). X14 (do not hold out) is available only before the pilot, not after it.

**Evidence checked.**

- Old §5.8 (line 193) "excluded … if the pilot is held out" left the choice open. Option X14 in `open-decisions.md` §4 (≈ 25 L4-hours) changes the n of every SDE and is a choice that could follow pilot data.
- Holding out is the conservative planning case (n − 50 SDEs in the table).

**Exact edit** (edit IDs: E38; old text is quoted from `spec-final/preregistration.md`).

**E38: §5.8: pilot hold-out fixed at approval; X14 closed after the pilot (D5)**

Old (exact, from `spec-final/preregistration.md`):

````text
8. **Pilot items:** excluded from main analyses if the pilot is held out (OD-10).
````

New:

````text
8. **Pilot items:** held out from every main analysis. This default is fixed at approval (OD-10, OD-74). Option X14 (do not hold out the pilot) is available only before the pilot starts; after the pilot it is a deviation (§9).
````

**Cross-file effects.** `open-decisions.md` X14 and OD-10: a pre-pilot decision; `spec.md` §2.2 (line 81) must match.

### P12 (R2 B3 (per-question labels); R1 minor (Yes wording)): accept, priority A, needs Ciro: no

**Summary.** Each question line now names θ, its Yes side and δ and points to §2.2. The Yes definition is no longer restated with "mean > 0" (which skipped the Holm test).

**Evidence checked.**

- Old lines 42, 51, 59, 83, 90, 97 and 129 each restated the rule. They disagreed with §2.2 (for example "Yes: mean L > 0" has no test) and with `spec.md:173`, which has the unadjusted parenthetical "(the 95% CI excludes 0 on that side)".
- One source of truth (AGENTS.md, README rule 5): the table in §2.2.

**Exact edit** (edit IDs: E07, E09, E11, E16, E17, E18, E29; old text is quoted from `spec-final/preregistration.md`).

**E07: Q2.1 labels: pointer to §2.2 (R2 B3, R1 minor)**

Old (exact, from `spec-final/preregistration.md`):

````text
- **Yes:** D < 0 (dLLM loses more in Spanish). **No:** CI90 ⊂ ±δ. **Reverse:** D > 0. **Inconclusive:** otherwise.
````

New:

````text
- **Labels:** §2.2 with θ = D, Yes side negative (the dLLM loses more in Spanish), δ as below.
````

**E09: Q2.2 labels: pointer to §2.2 (R1 minor)**

Old (exact, from `spec-final/preregistration.md`):

````text
- **Yes:** mean L > 0 (Spanish needs more forwards). **No:** CI90 ⊂ ±0.0953. **Reverse:** mean L < 0. **Inconclusive:** otherwise.
````

New:

````text
- **Labels:** §2.2 with θ = mean L, Yes side positive (Spanish needs more forwards), δ = log 1.10.
````

**E11: Q2.3 labels: pointer to §2.2 (R1 minor)**

Old (exact, from `spec-final/preregistration.md`):

````text
- **Yes:** mean G > 0 (the dLLM's relative speed is worse in Spanish, i.e. the speedup is smaller). **No:** CI90 ⊂ ±0.0953. **Reverse:** mean G < 0. **Inconclusive:** otherwise.
````

New:

````text
- **Labels:** §2.2 with θ = G, Yes side positive (the dLLM's relative speed is worse in Spanish, i.e. the speedup is smaller), δ = log 1.10.
````

**E16: Q2.9 labels: pointer to §2.2 (R1 minor)**

Old (exact, from `spec-final/preregistration.md`):

````text
- **Yes:** mean I > 0 (the ratio grows more in Spanish). **No:** CI90 ⊂ ±0.0953. **Reverse:** mean I < 0. **Inconclusive:** otherwise.
````

New:

````text
- **Labels:** §2.2 with θ = I, Yes side positive (the ratio grows more in Spanish), δ = log 1.10.
````

**E17: Q3a.1 labels: pointer to §2.2**

Old (exact, from `spec-final/preregistration.md`):

````text
- **Yes:** DiD < 0 (Spanish drops more). **No:** CI90 ⊂ ±δ. **Reverse:** DiD > 0. **Inconclusive:** otherwise.
````

New:

````text
- **Labels:** §2.2 with θ = DiD, Yes side negative (Spanish drops more), δ as below.
````

**E18: Q3a.2 labels: pointer to §2.2; pooled-ratio SE (R2 M3)**

Old (exact, from `spec-final/preregistration.md`):

````text
- **Yes:** DiD > 0 (broken words rise more in Spanish). **No:** CI90 ⊂ ±1. **Reverse:** DiD < 0. **Inconclusive:** otherwise.
````

New:

````text
- **Labels:** §2.2 with θ = DiD of pooled BW, Yes side positive (broken words rise more in Spanish), δ = 1. Its planning SD comes from the bootstrap SE of the pilot contrast (§4.2), not from an assumed per-item SD.
````

**E29: Q3b.3 labels: pointer to §2.2 (R1 minor)**

Old (exact, from `spec-final/preregistration.md`):

````text
- **Yes:** < 0 (larger reduction in Spanish). **No:** CI90 ⊂ ±1. **Reverse:** > 0. **Inconclusive:** otherwise.
````

New:

````text
- **Labels:** §2.2 with θ = the DiD of BW, Yes side negative (larger reduction in Spanish), δ = 1.
````

**Cross-file effects.** `spec.md` §2.7 line 173 (the parenthetical, R1 minor) and each question's label bullets in `spec.md` (Q2.1 to Q3b.3); `shells.md:61` ("the 95% CI (Holm) is entirely below 0").

### P13 (R2 B3 (Q3b.2)): accept, priority A, needs Ciro: no

**Summary.** Q3b.2 branches become one ordered, exhaustive table. The old labels could co-occur ("No (adjacency)" with "Yes", and both "No" branches).

**Evidence checked.**

- Old line 124: "No (adjacency): CI90 of Δ_adj ⊂ ±1" and "No (any boundary-like constraint): CI90 of Δ_plc ⊂ ±1" can both hold. "Yes" can hold alongside "No (adjacency)" if Δ_adj is inside and Δ_plc is significantly negative.
- Ordered table: Inside(Δ_adj) → Inside(Δ_plc) → Reverse → Yes on both → Inconclusive. Exclusive by order; "Yes" needs both contrasts negative and "Reverse" needs one positive, so they cannot co-occur.

**Exact edit** (edit IDs: E28; old text is quoted from `spec-final/preregistration.md`).

**E28: Q3b.2 branches as an ordered, exhaustive table (R2 B3)**

Old (exact, from `spec-final/preregistration.md`):

````text
- **Yes (word identity matters beyond adjacency):** Δ_adj < 0 and Δ_plc < 0, both after Holm. **No (adjacency):** CI90 of Δ_adj ⊂ ±1. **No (any boundary-like constraint):** CI90 of Δ_plc ⊂ ±1. **Reverse:** Δ_adj > 0 or Δ_plc > 0 after Holm. **Inconclusive:** otherwise [proposed, OD-53].
````

New:

````text
- **Labels** (Δ_adj = BW(`one-per-word`) − BW(no-adjacent-pair); Δ_plc = BW(`one-per-word`) − BW(shifted-boundary placebo); per model × benchmark; Holm m = 8; δ = 1), in this order [proposed, OD-53; R2 B3]:
  1. CI90 of Δ_adj ⊂ (−1, +1): **No (adjacency)**. If Δ_plc is also Yes, the note "placebo also differs" is added.
  2. CI90 of Δ_plc ⊂ (−1, +1): **No (any boundary-like constraint)**.
  3. Δ_adj or Δ_plc is Reverse after Holm: **Reverse**, naming the contrast.
  4. Δ_adj and Δ_plc are both Yes (negative after Holm): **Yes (word identity matters beyond adjacency)**. This would be new.
  5. Otherwise: **Inconclusive**.
````

**Cross-file effects.** `spec.md` Q3b.2 (lines 509–513).

### P14 (R2 B3 (Q2.4); R2 minor (≤ vs <)): accept, priority A, needs Ciro: no

**Summary.** Q2.4 labels use open intervals and are exclusive by the sign of R̂_B and the CI.

**Evidence checked.**

- Old line 66 uses "> 0.0953" for "AR faster" with CI95 > 0, "< 0.0953" for equivalence ("⊂ ±0.0953") and a mix of > and ≥ at the margin. Exclusive in practice but not written so. The open-interval convention of §2.2 fixes the boundary.

**Exact edit** (edit IDs: E14; old text is quoted from `spec-final/preregistration.md`).

**E14: Q2.4 labels: open intervals, exclusive (R2 B3, ≤ vs <)**

Old (exact, from `spec-final/preregistration.md`):

````text
- **Labels per B:** "AR faster" if CI95 > 0 and R̂_B > 0.0953; "equivalent" if CI90 ⊂ ±0.0953; "dLLM faster" if CI95 < 0 and R̂_B < −0.0953; otherwise "unresolved".
````

New:

````text
- **Labels per B** (open intervals, §2.2): "equivalent" if CI90 ⊂ (−0.0953, +0.0953); "AR faster" if the CI95 lower end > 0 and R̂_B ≥ 0.0953; "dLLM faster" if the CI95 upper end < 0 and R̂_B ≤ −0.0953; otherwise "unresolved". The labels are exclusive: "equivalent" requires |R̂_B| < 0.0953, and the other two require |R̂_B| ≥ 0.0953 with opposite signs.
````

**Cross-file effects.** `spec.md` Q2.4 line 346 (the label sentence with "[proposed: spec-writer, OD-37]" and "outside the ±10% band").

### P15 (R2 M3): accept, priority A, needs Ciro: no

**Summary.** Each question gets a named variance source (§4.2). Pooled ratios and corpus metrics take the SD from the bootstrap SE. The √ error in the recomputation rule is fixed.

**Evidence checked.**

- Pilot scope (OD-12) has no timing-mode cells for Q2.3 unless timing mode exists at pilot time, no E3a-2 planner cells, no E3b arms, no 8-shot cells and no batched runs. Those questions get a proxy or wait for their own first runs. Since the planning verdict changes no label (D2), a late source changes a caveat only.
- Error in the old recomputation rule (`preregistration.md:173`, old): it applies √(n_pilot/n_main) to an SE and then divides by √n_main as if it were an SD. The SDE is then too small by a factor of √n_main. Check: FLORES SD 8 per sentence, n_pilot = 50, n_main = 1012, Holm m = 6: the direct formula gives 0.875; the corrected SE route gives 0.875 (`sde_check.py`, `sde_extra.py`).
- The reviewer's "Minor" SDE table (R2) is not in the repository (`reviews/` holds only the consolidated file). Its values were recomputed here instead (row 28).

**Exact edit** (edit IDs: E33, E34; old text is quoted from `spec-final/preregistration.md`).

**E33: §4 recomputation rule: planning-only, SD from the variance source, √ formula fix (R2 M3)**

Old (exact, from `spec-final/preregistration.md`):

````text
**Recomputation rule (fixed now)** [proposed, OD-29]:
1. After the pilot, estimate the per-item SD of each primary contrast on the pilot items with the question's own cells (chrF++: bootstrap SE of the corpus contrast on the pilot sentences × √(n_pilot / n_main)).
2. Recompute SDE, equivalence reach and non-inferiority reach with the same formula, m and the main n.
3. Apply the verdict to the point estimate of the SD; report also the value at the upper end of the 80% CI of the SD.
4. Write the values as a dated addendum below (§4.1) and in `results/<exp>/sde.csv` before analyzing any main-run data.
5. δ is not changed.
````

New:

````text
**Planning recomputation rule** (fixed now; a planning caveat only, D2) [proposed, OD-29, OD-74]:
1. After the pilot, estimate the SD of each primary contrast from the variance source of §4.2. For a pooled ratio or a corpus metric, SD_pilot = SE_boot × √n_pilot, where SE_boot is the paired bootstrap SE of the contrast on the pilot items. The SE at the main n is SE_boot × √(n_pilot / n_main). The earlier wording applied √(n_pilot/n_main) to an SD and divided by √n_main again, which understated the SDE by a factor of √n_main. Check: FLORES SD 8, n_pilot 50, n_main 1012, Holm m = 6: 0.875 by either route.
2. Compute the SDE, the "No" reach and the guard reach with the same formulas, m and the main n (n or n − 50, per OD-10).
3. Apply the planning verdict to the point estimate of SD; also report the values at the upper end of the 80% interval of SD.
4. Write the values as a dated addendum in §4.1 and in `results/<exp>/sde.csv` before any main-run data is analysed. A changed planning verdict is reported, not treated as a deviation.
5. δ is not changed. The planning verdict never changes an observed label (D2).
````

**E34: §4.2 new: variance sources per question (R2 M3)**

Old (exact, from `spec-final/preregistration.md`):

````text
(empty until the pilot has run)
````

New:

````text
(empty until the pilot has run)

### 4.2 Variance sources for the planning SDE (R2 M3)
[proposed, OD-74; planning caveat only]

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
````

**Cross-file effects.** `spec.md` §2.8 recomputation rule (lines 242–249) must receive the same fix; `results-schema.md` `sde.csv` gets a `variance_source` column.

### P16 (R2 M6): accept, priority A, needs Ciro: no

**Summary.** Q3a.5 defines the English cost level by the same top-k anchor cells (k = 2 and 4), keeps the percentile rule and makes its labels exclusive. Its sizing is given by simulation.

**Evidence checked.**

- Old line 111 says "at each cost level" but es and en forwards per word differ, so the English level was undefined. The anchor definition fixes it.
- Sizing (§3.3, measured by simulation, assumed model): under a true tie, "carries over" is reached in 9.5% ± 2.1 pp of MGSM-size runs (n = 250) and 100% of FLORES-size runs (n = 1012, 60 reps); under a true regret equal to δ, "does not carry over" is reached in 34.5% ± 3.4 pp (MGSM) and 50% ± 6.5 pp (FLORES).
- The reverse-percentile variant was tested and rejected: 17.5% ± 2.7 pp "carries over" at a true regret equal to δ (MGSM-size), against 2.0% ± 1.0 pp for the percentile rule.

**Exact edit** (edit IDs: E23, E24, E25; old text is quoted from `spec-final/preregistration.md`).

**E23: Q3a.5: English cost level (anchor cells) (R2 M6)**

Old (exact, from `spec-final/preregistration.md`):

````text
- **Outcome:** regret R = S_es(p*_es) − S_es(p*_en) at each cost level, both selections inside every resample (R ≥ 0).
````

New:

````text
- **Outcome:** regret R = S_es(p*_es) − S_es(p*_en) at each cost level, both selections inside every resample (R ≥ 0).
  - **English cost level** [R2 M6; OD-75]: a cost level is defined by top-k with k = 2 or k = 4 (the anchor cells). p*_es is the argmax of the Spanish scores at the Spanish level (Spanish forwards per output word of that top-k cell). p*_en is the argmax of the English scores at the English level (English forwards per output word of the same top-k cell). S_es(p*_en) is read by interpolating the Spanish curve of p*_en at the Spanish level.
````

**E24: Q3a.5 labels: order made exclusive**

Old (exact, from `spec-final/preregistration.md`):

````text
- **Labels** [proposed, OD-49]: "carries over" if the 95th percentile of R < δ; "does not carry over" if the 5th percentile of R > 0 and R̂ ≥ δ; otherwise "inconclusive". "Reverse" does not apply.
````

New:

````text
- **Labels** [proposed, OD-49], in this order: "carries over" if the 95th percentile of R < δ; else "does not carry over" if the 5th percentile of R > 0 and R̂ ≥ δ; else "inconclusive". "Reverse" does not apply. The labels are exclusive and exhaustive by this order.
````

**E25: Q3a.5 sizing by simulation (R2 M6)**

Old (exact, from `spec-final/preregistration.md`):

````text
- **δ:** 5 pp / 2 chrF++. **Family:** none (one regret per model × benchmark × level, descriptive across levels) [proposed].
````

New:

````text
- **δ:** 5 pp / 2 chrF++. **Family:** none (one regret per model × benchmark × level, descriptive across levels) [proposed].
  - **Sizing** [measured by simulation, assumed model; `reviews/2026-11-02-proposals/task1-preregistration.md` §3]: under a true tie, "carries over" is reached in about 10% of MGSM-size runs (n = 250, δ = 5 pp) and in all FLORES-size runs (n = 1012, δ = 2 chrF++). Under a true regret equal to δ, "does not carry over" is reached in about a third of MGSM-size runs and in about half of FLORES-size runs. So MGSM regret labels will mostly be "inconclusive". This confirms the planning verdict "cannot decide at this n" for MGSM; it is a property of n, not a defect of the rule. The percentile rule is kept: a reverse-percentile variant gives "carries over" in 17.5% of MGSM-size runs at a true regret equal to δ.
````

**Cross-file effects.** `spec.md` Q3a.5 (lines 470–475): the English level and the sizing note.

### P17 (R2 M7): accept, priority A, needs Ciro: no

**Summary.** Dream's corpus metrics (FLORES chrF++, pooled broken-word rate) sum the per-sentence sufficient statistics of both seeds before the corpus statistic. Item-level scores still average the two seeds.

**Evidence checked.**

- Old §2.1 covered only item-level Dream scores. Averaging two corpus chrF++ values is not the corpus chrF++ of the pooled statistics, so the corpus rule was undefined for Dream.

**Exact edit** (edit IDs: E04; old text is quoted from `spec-final/preregistration.md`).

**E04: §2.1: Dream corpus seeds**

Old (exact, from `spec-final/preregistration.md`):

````text
- Dream: the item's value is the mean over its two seeds; seeds are not resampled [proposed, OD-15].
````

New:

````text
- Dream: the item's value is the mean over its two seeds; seeds are not resampled [proposed, OD-15].
- Dream corpus metrics (FLORES chrF++ and the pooled broken-word rate): the per-sentence sufficient statistics of both seeds are summed before the corpus statistic is computed. Scores are not averaged across seeds, and the seeds are not resampled [proposed, OD-76].
````

**Cross-file effects.** `spec.md` §2.7 (the Dream two-seed bullet).

### P18 (R2 M8): modify, priority A, needs Ciro: yes

**Summary.** Q2.3 part (i) (per-language speed) is kept as a decision with its own family, m = 12 (16 with Nemotron), and its SDE row is added. The alternative (drop the decision value) would remove part of a decided question.

**Evidence checked.**

- `decisions/01` Q2.3 asks two things: whether the dLLM takes less time per item, and whether the speedup is smaller in Spanish. OD-35 chose the second as primary. The first is decided, so it needs a rule.
- Own family m = 12 (3 pairs × 2 benchmarks × 2 languages). Planning SDE at the Q2.3 SD assumption (0.3–0.6, [hypothesis]): MGSM 7.3–15.1% (n = 250), FLORES 3.6–7.2% (n = 1012); 100-item subsample: 11.8–24.9% (not used). The Q2.3 SD is itself an assumption.
- Holm over the primary family (m = 6) is unchanged.

**Exact edit** (edit IDs: E12, E39; old text is quoted from `spec-final/preregistration.md`).

**E12: Q2.3 part (i): per-language speed as a decision with its own family, m = 12 (R2 M8)**

Old (exact, from `spec-final/preregistration.md`):

````text
- **Secondary decision (same labels, own family):** per language, mean log(t_dLLM / t_AR) < 0 means "the dLLM is faster".
````

New:

````text
- **Part (i), per-language speed (a decision with its own family; OD-68, needs Ciro):** per language, θ = mean log(t_dLLM / t_AR), Yes side negative ("the dLLM is faster"), δ = log 1.10, labels by §2.2. Family: pair × benchmark × language, m = 12 (16 with Nemotron), separate from the family of G. Its planning SDE row is in §4. The first part of the decided Q2.3 question needs a decision rule, so "no decision value" is not an option here.
````

**E39: §6: Q2.3 part (i) is a decision with its own family (R2 M8)**

Old (exact, from `spec-final/preregistration.md`):

````text
- Secondary outcomes, descriptive benchmarks and sensitivity analyses get no multiplicity correction and carry no decision value.
````

New:

````text
- Secondary outcomes, descriptive benchmarks and sensitivity analyses get no multiplicity correction and carry no decision value. Exception, decided in the question: Q2.3 part (i) is a decision with its own family (OD-68).
````

**Cross-file effects.** `spec.md` Q2.3 (lines 321–336): the secondary decision and its family; `open-decisions.md` OD-68.

### P19 (T1): accept, priority B, needs Ciro: no

**Summary.** Full-canvas pairs (LL, DR): Q2.3 time is set by the cap and k. A preregistered expectation, with an adjusted G reported beside G. No label change.

**Evidence checked.**

- `decisions/01` Q2.3 and `spec.md` T1 [reviewer]: the cap sets the forwards in full-canvas runs (LL and DR run cap/k forwards, `decisions/01` Q2.2 scope note), so G mostly reflects the AR's Spanish output length. [sourced: `decisions/01` Q2.2 scope note; the cap fact is the same citation].

**Exact edit** (edit IDs: E06; old text is quoted from `spec-final/preregistration.md`).

**E06: new §2.3 and §2.4: DT1–DT7 expectations, flags and timing protocol (T1, T3, T4, T5, T6)**

Old (exact, from `spec-final/preregistration.md`):

````text
## 3. Questions with a decision rule
````

New:

````text
### 2.3 Expectations, flags and protocol (design threats DT1–DT7)
[proposed; thresholds fixed now (D5), OD-79 and OD-80 (provisional IDs, see the proposal §0). A flag carries no decision value unless a question says so.]
- **DT1, expectation (Q2.3, full-canvas pairs LL and DR; OD-79):** the dLLM's time is set by the cap and k, not by content, so G mostly tracks the AR's output length in each language. Report G beside an adjusted G (descriptive: a regression on the AR's log output tokens per item). Neither changes a label.
- **DT2 (Q2.2):** see the secondary bullet under Q2.2 (log(1 / content TPF)).
- **DT3, tokens past EOS:** report, per cell and language, the share of generated tokens that come after each item's first end-of-text token. Flag a contrast "EOS-imbalanced" if the Spanish and English shares differ by 5 pp or more. Q2.4 keeps its decided numerator (equal forced compute per item for both sides); the pre-EOS words/s is a sensitivity row beside it. The flag labels the Q2.3 and Q2.4 rows and changes no label.
- **DT4, timing order and clocks:** the timed runs of each (cell, batch) are interleaved with the other timed cells in a seeded random order (seed recorded). Each run records its SM and memory clocks, GPU temperature, power state, run index and order seed. Flag a run whose SM clock is below 95% of the session's maximum. Flagged runs are kept (§5.9) and their count is reported.
- **DT5, truncation imbalance:** flag "truncation-imbalanced" a contrast whose Spanish and English truncation rates differ by 5 pp or more. The §5.2 sensitivity analysis is then printed beside the primary. The primary label does not change. The 5 pp value equals the accuracy δ: an imbalance of that size can by itself move an accuracy contrast by δ if every truncated item is wrong.
- **DT6, MMLU-ProX extraction asymmetry:** flag "extraction-asymmetric" if the extraction-miss rates of the two languages differ by 5 pp or more. The symmetric-regex sensitivity (§5.3) is printed beside the primary. The primary stays the lm-eval regex (decided).
- **DT7:** see §5.1 (leading whitespace stripped before the FLORES newline cut).

### 2.4 Timing protocol (DT4)
- GPU exclusive; CUDA events at each forward; no synchronisation except at item edges [decided, `decisions/02` §1.3].
- Q2.3: each item timed once after 5 warmup items [OD-34]. Q2.4: 5 warmup and 10 measured runs per batch [decided].
- Run order is interleaved and seeded, and each run records the fields in DT4 plus the engine ("HF generate" or "our loop").

## 3. Questions with a decision rule
````

**Cross-file effects.** `spec.md` Q2.3 interpretation.

### P20 (T2): modify, priority B, needs Ciro: no

**Summary.** T2 is a preregistered secondary for Q2.2 (log(1 / content TPF) contrast), not a co-primary. The decided primary stays forwards per problem.

**Evidence checked.**

- `decisions/01` Q2.2 measures forward passes per problem (decided); `decisions/02` §3 has one primary outcome per question. A co-primary would be a second decision outcome in a family of two and changes the decided question. The decomposition is already decided as descriptive, so the contrast goes there with its own CI.
- The reviewer's own wording ("co-primary") is rejected for this reason; the substance (mixed factors) is kept.

**Exact edit** (edit IDs: E10; old text is quoted from `spec-final/preregistration.md`).

**E10: Q2.2 secondary: log(1 / content TPF) beside the primary (T2 as secondary, not co-primary)**

Old (exact, from `spec-final/preregistration.md`):

````text
- **Descriptive:** the decomposition of the es/en forwards-per-item ratio into words per item × tokens per word × forwards per token; LLaDA and Dream forwards per output word es vs en.
````

New:

````text
- **Descriptive:** the decomposition of the es/en forwards-per-item ratio into words per item × tokens per word × forwards per token; LLaDA and Dream forwards per output word es vs en.
- **Secondary, no decision value (DT2):** the es − en contrast of log(1 / content TPF), with its CI, beside the primary. It shows whether the forwards difference comes from words, tokens or forwards per token. It is not a co-primary: the decided primary is forwards per problem (`decisions/01` Q2.2), and one primary per question holds (`decisions/02` §3) [proposed, OD-77].
````

**Cross-file effects.** `spec.md` Q2.2 (lines 305–318) and `results-schema.md` (a `tpf_content_log` contrast column or a derived one).

### P21 (T3): modify, priority B, needs Ciro: no

**Summary.** Q2.4 keeps the decided numerator (forced-length tokens ÷ tokens per word, equal compute per item for both sides). The share of tokens after each item's first EOS is reported per cell (DT3), and pre-EOS words/s is a sensitivity row beside it.

**Evidence checked.**

- T3 (the reviewer): the forced length past EOS. The review asks only that the share of tokens past EOS be reported.
- Keeping the numerator is right. Under the forced-length protocol, both sides spend the same compute per item (`decisions/01` Q2.4, Peng et al. 2510.18480 §4.2.2). Counting only pre-EOS words would reward the model that answers at a shorter length, which is the same answer-length confound as T1 and would make the comparison about verbosity, not speed.
- The earlier draft of this row, which switched the primary to pre-EOS words, was rejected on this ground.

**Exact edit** (edit IDs: E13, E06; old text is quoted from `spec-final/preregistration.md`).

**E13: Q2.4 outcome: words before EOS, Welch t (DT3, R2 minor t vs z)**

Old (exact, from `spec-final/preregistration.md`):

````text
- **Outcome** [proposed, OD-37]: per (pair, language, batch B), R_B = log(words/s_AR / words/s_dLLM), words/s = B × forced length / wall ÷ tokens per word (Q0.1, that model and language). CI over the 10 measured batches per side (independent samples bootstrap).
````

New:

````text
- **Outcome** [proposed, OD-37; revised for DT3, OD-78]: per (pair, language, batch B), R_B = log(words/s_AR / words/s_dLLM), where words/s = Σ output words before each item's first end-of-text token ÷ batch wall time. The numerator is the decided one: forced-length tokens ÷ tokens per word, so both sides spend the same compute per item. The share of forced tokens after each item's first EOS is reported per cell (DT3). Sensitivity, no label: words/s counting only words before EOS, reported beside the primary, so that a model that answers at a different length is visible. Each side's 10 measured runs give a log mean and an SE. CI95 and CI90 come from the Welch t on the difference of log means (df from Welch), not from a bootstrap of 10 runs [R2 minor].
````

**E06** is the same edit as shown under an earlier row; it is not repeated.

**Cross-file effects.** `spec.md` Q2.4 outcome (the words/s definition) and `results-schema.md` (EOS-share column and a `words_pre_eos` sensitivity column).

### P22 (T4): accept, priority B, needs Ciro: no

**Summary.** Timed runs are interleaved in a seeded random order, with clocks, temperature, power state, run index and order seed recorded. A flag for clocks below 95% of the session maximum; no exclusions.

**Evidence checked.**

- Timing protocol (`decisions/02` §1.3): 5 warmup and 10 measured runs, GPU exclusive, but no order rule, so drift could follow cell order. Randomised, seeded order plus recorded clocks is the standard fix; the clock threshold is [proposed].

**Exact edit** (edit IDs: E06; old text is quoted from `spec-final/preregistration.md`).

**E06** is the same edit as shown under an earlier row; it is not repeated.

**Cross-file effects.** `results-schema.md`: add `run_index`, `order_seed`, `sm_clock_mhz`, `mem_clock_mhz`, `gpu_temp_c`, `power_state` and `engine` (the review's §3.3 asks for `engine` too). Check existing names first.

### P23 (T5): accept, priority B, needs Ciro: yes

**Summary.** Truncation-imbalance flag at 5 pp. The primary label does not change; the §5.2 sensitivity is printed beside it.

**Evidence checked.**

- The 5 pp threshold equals the accuracy δ. The justification: an imbalance of that size can by itself move an accuracy contrast by δ if every truncated item is wrong. [hypothesis: bound, not a measurement]. The threshold needs approval because D5 freezes every threshold.

**Exact edit** (edit IDs: E36, E06; old text is quoted from `spec-final/preregistration.md`).

**E36: §5.2: truncation-imbalance flag (T5)**

Old (exact, from `spec-final/preregistration.md`):

````text
Sensitivity analysis: drop items truncated in any cell of the contrast.
````

New:

````text
Sensitivity analysis: drop items truncated in any cell of the contrast. Flag (DT5): a contrast whose Spanish and English truncation rates differ by 5 pp or more is labelled "truncation-imbalanced", and the sensitivity analysis is then printed beside the primary; the primary label does not change [proposed, OD-80].
````

**E06** is the same edit as shown under an earlier row; it is not repeated.

**Cross-file effects.** `results-schema.md`: `truncated` already exists per row (check); the flag is computed per contrast, so a `flag_truncation_imbalance` column is needed if it is stored.

### P24 (T6): accept, priority B, needs Ciro: yes

**Summary.** MMLU-ProX extraction-asymmetry flag at 5 pp; the symmetric regex is printed beside the lm-eval primary.

**Evidence checked.**

- Same justification as row 23. Extraction misses are already logged (`decisions/02` §1.1: "Log the extraction-miss rate per language").

**Exact edit** (edit IDs: E37, E06; old text is quoted from `spec-final/preregistration.md`).

**E37: §5.3: MMLU-ProX extraction-asymmetry flag (T6)**

Old (exact, from `spec-final/preregistration.md`):

````text
Sensitivity: MGSM `strict-match`, MMLU-ProX symmetric regex (both secondary).
````

New:

````text
Sensitivity: MGSM `strict-match`, MMLU-ProX symmetric regex (both secondary). Flag (DT6): if the extraction-miss rates of the two languages differ by 5 pp or more, the MMLU-ProX contrast is labelled "extraction-asymmetric" and the symmetric regex is printed beside the primary. The primary stays the lm-eval regex [proposed, OD-80].
````

**E06** is the same edit as shown under an earlier row; it is not repeated.

**Cross-file effects.** `results-schema.md`: `extraction_miss` per row (check existing name).

### P25 (T7): accept, priority B, needs Ciro: no

**Summary.** Leading whitespace is stripped before the FLORES newline cut.

**Evidence checked.**

- Old §5.1: "FLORES outputs are also cut at the first newline [decided]." If an output starts with a newline, the cut gives an empty string. Stripping first avoids that; it is a clarification of a decided cut.

**Exact edit** (edit IDs: E35; old text is quoted from `spec-final/preregistration.md`).

**E35: §5.1: leading whitespace stripped before the FLORES newline cut (T7)**

Old (exact, from `spec-final/preregistration.md`):

````text
FLORES outputs are also cut at the first newline [decided].
````

New:

````text
FLORES outputs are also cut at the first newline [decided]. Leading whitespace is stripped before this cut, so that an output that starts with a newline is not cut to nothing [proposed, DT7, OD-81].
````

**Cross-file effects.** `spec.md` §2.2 (cut rules) if it repeats the newline cut.

### P26 (R2 minor (consistent ρ)): accept, priority B, needs Ciro: no

**Summary.** The Q3b.3 SD uses the same ρ = 0.3–0.5 as the DiD rows (not ρ = 0). Its SDE values fall (MGSM 0.42–1.00, FLORES 0.42–0.99, IFEval 0.29–0.68).

**Evidence checked.**

- `spec.md` §2.8 (line 190) uses ρ = 0.3–0.5 for DiD rows; the Q3b.3 "√2 × the above" implies ρ = 0. The same ρ must apply to all rows.
- With ρ = 0, Q2.8 MMLU-ProX gives Holm SDE 7.0 pp, so it cannot decide; with ρ = 0.3–0.5 it is 4.9–8.2 pp (depends). Q2.1 MMLU-ProX is cannot-decide under both (7.9 pp at ρ = 0). The DiD rows keep ρ = 0.3–0.5, so no DiD row changes.
- Q3b.3 MGSM upper end is 1.00 pp at Holm m = 4, so "can decide" holds at the boundary. Reported as such.
- Q3a.2 broken-word SD is assumed directly (3–6), not derived from ρ. That is stated (E18).

**Exact edit** (edit IDs: E30, E32; old text is quoted from `spec-final/preregistration.md`).

**E30: Q3b.3 SDE uses the same ρ range as the DiD rows (R2 minor, consistent ρ; OD-82)**

Old (exact, from `spec-final/preregistration.md`):

````text
- **δ:** 1. **Family:** m = 4. **Precondition:** validation gate passed in both languages.
````

New:

````text
- **δ:** 1. **Family:** m = 4. **Precondition:** validation gate passed in both languages. **SDE:** the within-language arm SDs are converted with the same ρ = 0.3–0.5 as the DiD rows, SD = √(2(1 − ρ)) × within-language SD, not with ρ = 0 (§4).
````

**E32** is the same edit as shown under an earlier row; it is not repeated.

**Cross-file effects.** `spec.md` §2.8 Q3b.3 SD row ("√2 × the above") and its SDE row.

### P27 (R2 minor (t vs z)): accept, priority B, needs Ciro: no

**Summary.** The Q2.4 interval uses the Welch t on log throughput, and its SDE uses t(18): 2.7–6.9% (z gave 2.5–6.5%).

**Evidence checked.**

- Ten measured runs per side, so z overstates precision. t_{0.975,18} = 2.1009 and t_{0.80,18} = 0.8620 (scipy). The per-run CV is [hypothesis: 2–5%].

**Exact edit** (edit IDs: E13, E32; old text is quoted from `spec-final/preregistration.md`).

**E13** is the same edit as shown under an earlier row; it is not repeated.

**E32** is the same edit as shown under an earlier row; it is not repeated.

**Cross-file effects.** `spec.md` Q2.4 (the outcome and the decision bullets).

### P28 (R2 minor (SDE recomputations)): accept, priority A, needs Ciro: no

**Summary.** The SDE values that the file states were recomputed from the stated assumptions. All values reproduce to ±0.1 except those listed in evidence; they are corrected in the new table.

**Evidence checked.**

- Corrected: Q2.9 "No" reach 6–15% → 6.0–15.8%. Q2.2 "about the same" → 3.8–7.7% (unadjusted) and 4.2–8.5% (Holm-TOST, m = 2). Q2.3 FLORES at n − 50: 3.5–6.9% → 3.4–7.0%. Q3a.4 IFEval SDE upper end 7.4 → 7.3 pp. Q3a.5 MGSM reach 5.9–9.3 → 5.8–9.3 pp (rounding).
- Q2.4 (t), Q3b.1 guard (row 4) and Q3b.3 (row 26) are corrected as above.
- Reproduced without change: Q2.1 MMLU and FLORES, Q2.8, Q2.3 MGSM and subsample, Q3a.1 (all), Q3a.2 IFEval and FLORES, Q3a.4 MGSM and FLORES, Q3a.5 FLORES, Q3b.1 BW, Q3b.2 BW (m = 8).

**Exact edit** (edit IDs: E32; old text is quoted from `spec-final/preregistration.md`).

**E32** is the same edit as shown under an earlier row; it is not repeated.

**Cross-file effects.** `spec.md` §2.8 provisional table (lines 204–240) regenerated from `make_table.py`.

### P29 (R2 M1 ("95% CI (Holm)"); R1 minor (Yes wording)): accept, priority A, needs Ciro: no

**Summary.** The phrase "95% CI (Holm)" is removed from `preregistration.md`. Displayed CIs are unadjusted. The outside file that still uses it is listed.

**Evidence checked.**

- `preregistration.md` line 27 had "the Holm-level CI"; `shells.md:61` has "the es − en contrast's 95% CI (Holm)". The second is not in this file, but the fix is the same.

**Exact edit** (edit IDs: E05, E07; old text is quoted from `spec-final/preregistration.md`).

**E05** is the same edit as shown under an earlier row; it is not repeated.

**E07** is the same edit as shown under an earlier row; it is not repeated.

**Cross-file effects.** `shells.md:61`, `shells.md:250`, `shells.md:289–290` use "(Holm)" as a CI label; change to "Holm-adjusted p".

### P30 (R2 minor (≤ vs <)): accept, priority B, needs Ciro: no

**Summary.** Every containment test uses the open interval (−δ, +δ).

**Evidence checked.**

- `spec.md:178` has "|mean log ratio| ≤ log 1.10" and `spec.md:311` has "|mean log ratio| ≤ 0.0953". The file used "<". The open interval is now used in both.

**Exact edit** (edit IDs: E05, E14; old text is quoted from `spec-final/preregistration.md`).

**E05** is the same edit as shown under an earlier row; it is not repeated.

**E14** is the same edit as shown under an earlier row; it is not repeated.

**Cross-file effects.** `spec.md` lines 178 and 311.


## 3. Simulations and sizing (code, seeds, repetitions and results)

Each simulation below is quoted verbatim from the scratchpad, where it ran. The scratchpad is not part of the repository and may be cleared, so the code is kept here. The paired model is: item effect u_i plus planner noise e_ik, so that the SD of a difference between two planners is about 0.40 (MGSM scale, p_d ≈ 0.16).

### 3.1 Selection under ties, literal and all-pairs variants (Q3a.4)

````python
# Sim A (Q3a.4, D4): does a full-sample top planner + one-sided tests give false "unique best" under ties?
# Model: K planners, n paired items, score = item effect + planner noise (paired SD of a difference ~0.4).
# All planners truly tied. Rule (a): fixed top (argmax of full sample), each z_top,j > 1.645 (IUT, unadjusted).
# Rule (b): all-pairs simultaneous critical value c = q95 of max over pairs |z_ij| (Hsu-type); "unique best" iff z_top,j > c for all j.
import numpy as np
from statistics import NormalDist
rng = np.random.default_rng(0)
def run(K, n=250, reps=4000, s=0.283):
    fa = fb = 0
    # null distribution of max |z| over pairs (equal means), simulated once
    zs = []
    for _ in range(4000):
        x = rng.normal(0, s, (n, K)) + rng.normal(0, 0.25, (n, 1))
        mu = x.mean(0); sd = x.std(0, ddof=1)
        # pairwise standardized differences
        iu = np.triu_indices(K, 1)
        d = mu[:, None] - mu[None, :]
        sde = np.sqrt(np.add.outer(sd**2, sd**2) - 2*np.cov(x, rowvar=False)) / np.sqrt(n)
        z = d[iu] / sde[iu]
        zs.append(np.max(np.abs(z)))
    c = np.quantile(zs, 0.95)
    for _ in range(reps):
        x = rng.normal(0, s, (n, K)) + rng.normal(0, 0.25, (n, 1))
        mu = x.mean(0)
        top = int(np.argmax(mu))
        C = np.cov(x, rowvar=False)
        others = [j for j in range(K) if j != top]
        zt = []
        for j in others:
            dd = x[:, top] - x[:, j]
            zt.append(dd.mean() / (dd.std(ddof=1) / np.sqrt(n)))
        zt = np.array(zt)
        if np.all(zt > 1.645): fa += 1
        if np.all(zt > c): fb += 1
    return fa/reps, fb/reps, c
for K in [2, 3, 6]:
    fa, fb, c = run(K)
    print(f"K={K}: P(unique best | tie) fixed-top IUT = {fa:.3f}; all-pairs max-z (c={c:.3f}) = {fb:.3f}")
````

Result (seed 0, 4000 reps): literal fixed-top 1.645: K = 2: 10.2%, K = 3: 4.1%, K = 6: 1.1%; all-pairs max-|z| (Tukey-type, not Hsu): K = 2: 5.2%, K = 3: 0.3%, K = 6: 0.0%.

### 3.2 Fixed top, the threshold actually proposed (Q3a.4)

````python
# Sim A2 (Q3a.4, D4): fixed top = argmax of full sample; "top ahead of j" iff lower bound z_top,j > z.
# All planners truly tied (equal means). Paired items: score = u_i + e_ik, e ~ N(0, 0.283) (SD of a difference ~0.40), n = 250.
# Reports P(some top-ahead claim "unique best") = P(all K-1 lower bounds > 0 | tie). Seed 7, reps 4000.
import numpy as np
from statistics import NormalDist
rng = np.random.default_rng(7)
n, reps, s = 250, 4000, 0.283
zs = [1.96, NormalDist().inv_cdf(1-0.025/5)]   # 1.96 = one-sided 0.025; 2.576 = 0.025/5 (Holm-type across m = 5 model x benchmark cells)
for K in [2, 3, 4, 6]:
    hits = {z: 0 for z in zs}
    for _ in range(reps):
        x = rng.normal(0, s, (n, K)) + rng.normal(0, 0.25, (n, 1))
        mu = x.mean(0); top = int(np.argmax(mu))
        zt = []
        for j in range(K):
            if j == top: continue
            dd = x[:, top] - x[:, j]
            zt.append(dd.mean() / (dd.std(ddof=1) / np.sqrt(n)))
        zt = np.array(zt)
        for z in zs:
            if np.all(zt > z): hits[z] += 1
    print(f"K={K}: P(false unique best | tie): z=1.96 -> {hits[zs[0]]/reps:.4f}; z={zs[1]:.3f} -> {hits[zs[1]]/reps:.4f}  (MC SE ~{np.sqrt(0.05*0.95/reps):.4f})")
````

Result (seed 7, 4000 reps): K = 2: 4.88% at z = 1.96, 1.15% at z = 2.576; K = 3: 1.58% and 0.15%; K = 4: 0.67% and 0.05%; K = 6: 0.20% and 0.00%. MC SE at 5% ≈ 0.34 pp.

### 3.3 Regret rule for Q3a.5 (percentile vs reverse-percentile; sizing)

````python
# Sim B2 (R2 M6): compare the spec's percentile rule with a basic (reverse-percentile) variant for Q3a.5.
# Basic variant: U95 = 2*R_hat - P5(R_b); "carries over" if U95 < delta. Other labels as the spec.
# Same assumed model as sim_regret.py; FLORES-like scale: u SD 10 chrF++, planner noise SD 4.24 (paired SD of difference ~6), n=1012, delta=2.
import numpy as np, sys
rng = np.random.default_rng(2)
def gen(mu, n, su, se):
    u = rng.normal(0, su, (n, 1))
    return mu[None, :] + u + rng.normal(0, se, (n, len(mu)))
def run(mu_es, mu_en, n, delta, su, se, reps, B):
    res = {"pct_carry": 0, "pct_not": 0, "basic_carry": 0, "basic_not": 0}
    for _ in range(reps):
        xes = gen(mu_es, n, su, se); xen = gen(mu_en, n, su, se)
        pes = int(np.argmax(xes.mean(0))); pen = int(np.argmax(xen.mean(0)))
        R_hat = xes[:, pes].mean() - xes[:, pen].mean()
        idx = rng.integers(0, n, (B, n))
        Rb = np.empty(B)
        for b in range(B):
            a = xes[idx[b]]; c = xen[idx[b]]
            Rb[b] = a[:, int(np.argmax(a.mean(0)))].mean() - a[:, int(np.argmax(c.mean(0)))].mean()
        p5, p95 = np.quantile(Rb, [0.05, 0.95])
        if p95 < delta: res["pct_carry"] += 1
        elif p5 > 0 and R_hat >= delta: res["pct_not"] += 1
        U = 2*R_hat - p5
        if U < delta: res["basic_carry"] += 1
        elif p5 > 0 and R_hat >= delta: res["basic_not"] += 1
    return {k: round(v/reps, 3) for k, v in res.items()}
cfg = {"MGSM-like n250 d=0.05 (pp scale)": dict(n=250, delta=0.05, su=0.25, se=0.283, B=300, reps=200),
       "FLORES-like n1012 d=2 (chrF++)": dict(n=1012, delta=2.0, su=10.0, se=4.24, B=200, reps=60)}
scen = {"T0 tie": (0, 0), "T5 regret=delta": (1, 0), "T10 regret=2delta": (2, 0)}
for name, c in cfg.items():
    d = c["delta"]
    scale = d / (0.05 if c["delta"] < 1 else 2.0)  # unit: 0.05 for pp scale, 2.0 for chrF++
    print(name)
    for sname, (k_es, k_en) in scen.items():
        # regret = k*delta, realised as an offset of the Spanish-best planner (A) over B (English best)
        mu_es = np.array([k_es*d, 0.0, -0.02*(1/0.05 if d<1 else 1)*0.5*0 , 0.0]); mu_es[1] = 0.0
        mu_en = np.array([0.0, d, 0.0, 0.0]) if k_en == 0 else np.array([0.0, d, 0.0, 0.0])
        if sname == "T0 tie":
            mu_es = np.zeros(4); mu_en = np.zeros(4)
        elif sname == "T5 regret=delta":
            mu_es = np.array([d, 0.0, 0.0, 0.0]); mu_en = np.array([0.0, d, 0.0, 0.0])  # English best B; Spanish regret = d
        else:
            mu_es = np.array([2*d, 0.0, 0.0, 0.0]); mu_en = np.array([0.0, 2*d, 0.0, 0.0])  # regret = 2d
        print(" ", sname, run(mu_es, mu_en, c["n"], d, c["su"], c["se"], c["reps"], c["B"]))
````

Results (seed 2): MGSM-like (200 reps, B = 300, n = 250, δ = 5 pp): percentile rule, tie → carries 9.5% ± 2.1 pp, does not 2.0%; true regret δ → carries 2.0% ± 1.0 pp, does not 34.5% ± 3.4 pp; regret 2δ → does not 95.5% ± 1.5 pp. Reverse-percentile: tie → carries 67.0% ± 3.3 pp; regret δ → carries 17.5% ± 2.7 pp. FLORES-like (60 reps, B = 200, n = 1012, δ = 2 chrF++): percentile, tie → carries 100%; regret δ → carries 5.0% ± 2.8 pp, does not 50.0% ± 6.5 pp; regret 2δ → does not 100%. Monte Carlo SEs are √(p(1 − p)/reps).

Earlier run, same model, seed 1 (kept for the record):

Q3a.5 (seed 1, 300 reps, B = 300, n = 250 and 200, δ = 5 pp). Percentile rule. Result, n = 250: tie → carries 7.3%, not 1.0%; true regret δ → carries 2.3%, not 33.7%; true regret 2δ → not 98.0%. n = 200: tie → carries 1.0%; δ → carries 1.7%, not 31.3%; 2δ → not 91.7%. Earlier run; kept for the record.

Results (seed 1, 300 reps): n = 250: tie → carries 7.3%; δ → carries 2.3%, does not 33.7%; 2δ → does not 98.0%. n = 200: tie → carries 1.0%; δ → carries 1.7%, does not 31.3%; 2δ → does not 91.7%.

### 3.4 Arithmetic scripts (no randomness)

`make_table.py` (the new §4 table):

````python
# Regenerate the provisional SDE table of preregistration.md §4 (assumed SDs; [hypothesis]).
from statistics import NormalDist
from math import sqrt, exp
from scipy import stats
z = NormalDist().inv_cdf
def c_holm(m): return z(1-0.05/(2*m)) + z(0.80)      # SDE, Holm worst case
def c_no(): return z(0.95) + z(0.90)                  # "No" reach, unadjusted CI90 (primary)
def c_tost(m): return z(1-0.05/m) + z(0.90)           # Holm-TOST reach (sensitivity)
def fmt(v, unit):
    if unit == 'ratio': return f"{100*(exp(v)-1):.1f}%"
    if unit == 'pp': return f"{100*v:.1f} pp"
    return f"{v:.2f}"
rows = [
 # label, n, n50, m, sdlo, sdhi, unit, delta_label, delta_value, note
 ("Q2.1 MMLU-ProX", 588, 538, 6, .387, .648, 'pp', "5 pp", .05),
 ("Q2.1 FLORES", 1012, 962, 6, 8, 15, 'chr', "2 chrF++", 2),
 ("Q2.2 MGSM (log NFE ratio)", 250, 200, 2, .2, .4, 'ratio', "10%", None),
 ("Q2.3 MGSM, all items", 250, 200, 6, .3, .6, 'ratio', "10%", None),
 ("Q2.3 FLORES, all sentences", 1012, 962, 6, .3, .6, 'ratio', "10%", None),
 ("Q2.3 part (i), MGSM per language", 250, 200, 12, .3, .6, 'ratio', "10%", None),
 ("Q2.3 part (i), FLORES per language", 1012, 962, 12, .3, .6, 'ratio', "10%", None),
 ("Q2.3 100-item subsample", 100, None, 6, .3, .6, 'ratio', "10%", None),
 ("Q2.8 MMLU-ProX", 588, 538, 2, .387, .648, 'pp', "5 pp", .05),
 ("Q2.8 FLORES", 1012, 962, 2, 8, 15, 'chr', "2 chrF++", 2),
 ("Q2.9 MGSM, LLaDA / Llama-3", 100, None, 1, .2, .5, 'ratio', "10%", None),
 ("Q3a.1 MGSM", 250, 200, 5, .387, .648, 'pp', "5 pp", .05),
 ("Q3a.1 FLORES", 1012, 962, 5, 8, 15, 'chr', "2 chrF++", 2),
 ("Q3a.1 IFEval (block)", 541, 491, 5, .387, .648, 'pp', "5 pp", .05),
 ("Q3a.2 MGSM (BW per 100 words)", 250, 200, 5, 3, 6, 'bw', "1", 1),
 ("Q3a.2 IFEval (block)", 541, 491, 5, 3, 6, 'bw', "1", 1),
 ("Q3a.2 FLORES", 1012, 962, 5, 5, 10, 'bw', "1", 1),
 ("Q3a.4 MGSM (top vs j)", 250, 200, 5, .316, .5, 'pp', "5 pp", .05),
 ("Q3a.4 FLORES (top vs j)", 1012, 962, 5, 4, 8, 'chr', "2 chrF++", 2),
 ("Q3a.4 IFEval (top vs j)", 541, 491, 5, .316, .5, 'pp', "5 pp", .05),
 ("Q3a.5 MGSM (regret)", 250, 200, 1, .316, .5, 'pp', "5 pp", .05),
 ("Q3a.5 FLORES (regret)", 1012, 962, 1, 4, 8, 'chr', "2 chrF++", 2),
 ("Q3b.1 BW, MGSM", 250, 200, 4, 2, 4, 'bw', "1", 1),
 ("Q3b.1 BW, IFEval (block)", 541, 491, 4, 2, 4, 'bw', "1", 1),
 ("Q3b.1 BW, FLORES (LLaDA)", 1012, 962, 4, 4, 8, 'bw', "1", 1),
 ("Q3b.2 BW, MGSM", 250, 200, 8, 2, 4, 'bw', "1", 1),
 ("Q3b.2 BW, IFEval (block)", 541, 491, 8, 2, 4, 'bw', "1", 1),
 ("Q3b.2 BW, FLORES (LLaDA)", 1012, 962, 8, 4, 8, 'bw', "1", 1),
 ("Q3b.3 BW, MGSM (tier 2)", 250, 200, 4, 2*sqrt(2*0.5), 4*sqrt(2*0.7), 'bw', "1", 1),
 ("Q3b.3 BW, IFEval (tier 2)", 541, 491, 4, 2*sqrt(2*0.5), 4*sqrt(2*0.7), 'bw', "1", 1),
 ("Q3b.3 BW, FLORES (tier 2)", 1012, 962, 4, 4*sqrt(2*0.5), 8*sqrt(2*0.7), 'bw', "1", 1),
]
out = ["| Question × benchmark | n (n − 50) | m | SDE, Holm (n − 50) | \"No\" reach, unadjusted CI90 (primary) | Holm-TOST reach (sensitivity) | δ | Planning verdict at n |",
       "|---|---|---|---|---|---|---|---|"]
for lab, n, n50, m, lo, hi, unit, dl, dv in rows:


    sde_lo, sde_hi = c_holm(m)*lo/sqrt(n), c_holm(m)*hi/sqrt(n)
    no_lo, no_hi = c_no()*lo/sqrt(n), c_no()*hi/sqrt(n)
    to_lo, to_hi = c_tost(m)*lo/sqrt(n), c_tost(m)*hi/sqrt(n)
    if unit == 'ratio':
        dlim = 0.0953

        cmp_lo, cmp_hi = sde_lo, sde_hi
    else:
        dlim = dv
        cmp_lo, cmp_hi = sde_lo, sde_hi
    if cmp_hi <= dlim: verdict = "can decide"
    elif cmp_lo > dlim: verdict = "cannot decide at this n"
    else: verdict = "depends on the variance"
    def rng(a, b): return f"{fmt(a, unit)}–{fmt(b, unit)}"
    if n50:
        s50 = f"{fmt(c_holm(m)*lo/sqrt(n50), unit)}–{fmt(c_holm(m)*hi/sqrt(n50), unit)}"
        sde_cell = f"{rng(sde_lo, sde_hi)} ({s50})"
    else:
        sde_cell = rng(sde_lo, sde_hi)
    dtxt = dl
    out.append(f"| {lab} | {n}{' ('+str(n50)+')' if n50 else ''} | {m} | {sde_cell} | {rng(no_lo, no_hi)} | {rng(to_lo, to_hi)} | {dtxt} | {verdict} |")
print("\n".join(out))
````

`sde_extra.py` (reaches, Q2.3 part (i), Q2.4 with t(18), Q3b.3 with ρ, pilot check):

````python
from statistics import NormalDist
from math import sqrt, exp
z = NormalDist().inv_cdf
def pct(x): return 100*(exp(x)-1)
def c_sde(m): return z(1-0.05/(2*m)) + z(0.80)
def c_tost_holm(m): return z(1-0.05/m) + z(0.90)
def c_ci90(): return z(0.95) + z(0.90)
def c_guard_unadj(): return z(0.95) + z(0.80)
# Q2.3(i): per-language log time ratio, own family m=12 (pairs x benchmarks x languages), SD assumed as Q2.3 (0.3-0.6) [hypothesis]
for n in [250, 1012, 100]:
    for m in [12]:
        lo = c_sde(m)*0.3/sqrt(n); hi = c_sde(m)*0.6/sqrt(n)
        print(f"Q2.3(i) m={m} n={n}: Holm SDE {pct(lo):.1f}-{pct(hi):.1f}%  TOST-Holm reach {pct(c_tost_holm(m)*0.3/sqrt(n)):.1f}-{pct(c_tost_holm(m)*0.6/sqrt(n)):.1f}%")
print("Q2.3(i) m=16 (with Nemotron) n=250 SDE:", f"{pct(c_sde(16)*0.3/sqrt(250)):.1f}-{pct(c_sde(16)*0.6/sqrt(250)):.1f}%")
# Q2.4 with t(18) instead of z: 10 vs 10 runs, CV 2-5% per run
from math import sqrt
t975, t80 = 2.1009, 0.8620   # t_{0.975,18}, t_{0.80,18} (standard values; to be checked with scipy if available)
for cv in [0.02, 0.05]:
    se = sqrt(2*cv*cv/10)
    print(f"Q2.4 CV={cv}: z-SDE {pct((z(0.975)+z(0.8))*se):.2f}%  t18-SDE {pct((t975+t80)*se):.2f}%")
# Q3b.3 with rho consistent with the DiD rows: SD = sqrt(2(1-rho)) x within-language SD, rho in 0.3-0.5
for lab, n, m, lo, hi in [("MGSM BW", 250, 4, 2, 4), ("IFEval BW", 541, 4, 2, 4), ("FLORES BW", 1012, 4, 4, 8)]:
    f_lo = sqrt(2*(1-0.5)); f_hi = sqrt(2*(1-0.3))
    a = c_sde(m)*lo*f_lo/sqrt(n); b = c_sde(m)*hi*f_hi/sqrt(n)
    a2 = c_ci90()*lo*f_lo/sqrt(n); b2 = c_ci90()*hi*f_hi/sqrt(n)
    print(f"Q3b.3 {lab}: rho-consistent SD {lo*f_lo:.2f}-{hi*f_hi:.2f}; Holm m4 SDE {a:.2f}-{b:.2f}; TOST-Holm reach {c_tost_holm(m)*lo*f_lo/sqrt(n):.2f}-{c_tost_holm(m)*hi*f_hi/sqrt(n):.2f}")
# Q2.9 equivalence reach (m=1, unadjusted)
print("Q2.9 reach unadjusted:", f"{pct(c_ci90()*0.2/10):.1f}-{pct(c_ci90()*0.5/10):.1f}%")
print("Q2.2 reach unadjusted:", f"{pct(c_ci90()*0.2/sqrt(250)):.1f}-{pct(c_ci90()*0.4/sqrt(250)):.1f}%", " Holm-TOST m2:", f"{pct(c_tost_holm(2)*0.2/sqrt(250)):.1f}-{pct(c_tost_holm(2)*0.4/sqrt(250)):.1f}%")
# Q3b.1 guard: one-sided, unadjusted (m = 1 per benchmark)
for lab, n, lo, hi, unit in [("MGSM pp", 250, 0.224, 0.387, 1), ("IFEval pp", 541, 0.224, 0.387, 1), ("FLORES chrF", 1012, 3, 6, 1)]:
    print(f"Q3b.1 guard unadjusted {lab}: {c_guard_unadj()*lo/sqrt(n):.4f}-{c_guard_unadj()*hi/sqrt(n):.4f}")
print("Q3b.1 guard Holm m4 (old):", f"{c_sde(4)*0 + (z(1-0.05/4)+z(0.8))*0.224/sqrt(250):.4f}")
# Pilot SD formula check: FLORES SD 8 per sentence, n_pilot 50, n_main 1012
se_pilot = 8/sqrt(50)
print("pilot check: SDE = c*SE_pilot*sqrt(n_pilot/n_main) =", round(c_sde(6)*se_pilot*sqrt(50/1012),3), "vs direct", round(c_sde(6)*8/sqrt(1012),3))
print("t check: t(18) two-sided .975 and .80 via NormalDist not available; using standard values 2.1009, 0.8620")
````

`sde_check.py` (the original table's coefficients):

````python
# Recompute SDE / reach values used in preregistration.md §4 and spec.md §2.8.
# All arithmetic from stated assumptions; statistics.NormalDist for z; t from scipy if present.
from statistics import NormalDist
from math import sqrt, exp
N = NormalDist()
z = N.inv_cdf
def coef(m, kind):
    if kind == "sde":      # two-sided alpha .05 Holm worst case + power .80
        return z(1-0.05/(2*m)) + z(0.80)
    if kind == "tost":     # Holm TOST, one-sided alpha/m, power .80 (standard TOST: + z_{.90})
        return z(1-0.05/m) + z(0.90)
    if kind == "tost1":    # unadjusted TOST / CI90 containment (m = 1)
        return z(0.95) + z(0.90)
    if kind == "guard":    # one-sided 95% lower bound > -delta, power .80, unadjusted
        return z(0.95) + z(0.80)
    if kind == "guardholm":
        return z(1-0.05/m) + z(0.80)
def sde(sd, n, m, kind="sde"):
    return coef(m, kind) * sd / sqrt(n)
def pct(x): return 100*(exp(x)-1)
print("coefficients")
for m in [1,2,4,5,6,8]:
    print(f"m={m}: sde={coef(m,'sde'):.4f} tost_holm={coef(m,'tost'):.4f}")
print("tost unadjusted (CI90 containment):", round(coef(1,'tost1'),4), " guard unadjusted:", round(coef(1,'guard'),4))
print()
rows = [
 # label, n, m, sd_lo, sd_hi, mode(pp|ratio|chr), kind for table
 ("Q2.1 MMLU n588 m6 DiD", 588, 6, 0.387, 0.648, "pp"),
 ("Q2.1 MMLU n538 m6", 538, 6, 0.387, 0.648, "pp"),
 ("Q2.1 FLORES n1012 m6", 1012, 6, 8, 15, "chr"),
 ("Q2.1 FLORES n962 m6", 962, 6, 8, 15, "chr"),
 ("Q2.2 MGSM n250 m2 logL", 250, 2, 0.2, 0.4, "ratio"),
 ("Q2.2 MGSM n200 m2 logL", 200, 2, 0.2, 0.4, "ratio"),
 ("Q2.3 MGSM n250 m6 logG", 250, 6, 0.3, 0.6, "ratio"),
 ("Q2.3 FLORES n1012 m6 logG", 1012, 6, 0.3, 0.6, "ratio"),
 ("Q2.3 subsample n100 m6", 100, 6, 0.3, 0.6, "ratio"),
 ("Q2.8 MMLU n588 m2", 588, 2, 0.387, 0.648, "pp"),
 ("Q2.8 FLORES n1012 m2", 1012, 2, 8, 15, "chr"),
 ("Q2.9 n100 m1 logI", 100, 1, 0.2, 0.5, "ratio"),
 ("Q3a.1 MGSM n250 m5 DiD", 250, 5, 0.387, 0.648, "pp"),
 ("Q3a.1 IFEval n541 m5", 541, 5, 0.387, 0.648, "pp"),
 ("Q3a.1 FLORES n1012 m5", 1012, 5, 8, 15, "chr"),
 ("Q3a.4 MGSM n250 m5 within", 250, 5, 0.316, 0.5, "pp"),
 ("Q3a.4 IFEval n541 m5 within", 541, 5, 0.316, 0.5, "pp"),
 ("Q3a.4 FLORES n1012 m5 within", 1012, 5, 4, 8, "chr"),
 ("Q3a.5 MGSM n250 m1", 250, 1, 0.316, 0.5, "pp"),
 ("Q3a.5 FLORES n1012 m1", 1012, 1, 4, 8, "chr"),
 ("Q3a.2 MGSM BW n250 m5", 250, 5, 3, 6, "bw"),
 ("Q3a.2 IFEval BW n541 m5", 541, 5, 3, 6, "bw"),
 ("Q3a.2 FLORES BW n1012 m5", 1012, 5, 5, 10, "bw"),
 ("Q3b.1/Q3b.2 BW MGSM n250 m4", 250, 4, 2, 4, "bw"),
 ("Q3b.1/Q3b.2 BW IFEval n541 m4", 541, 4, 2, 4, "bw"),
 ("Q3b.1/Q3b.2 BW FLORES n1012 m4", 1012, 4, 4, 8, "bw"),
 ("Q3b.3 BW MGSM n250 m4 (tier2, sqrt2)", 250, 4, 2.828, 5.657, "bw"),
 ("Q3b.3 BW FLORES n1012 m4 (sqrt2)", 1012, 4, 5.657, 11.314, "bw"),
 ("Q3b.1 guard MGSM n250 (pp)", 250, 1, 0.224, 0.387, "pp"),
 ("Q3b.1 guard IFEval n541 (pp)", 541, 1, 0.224, 0.387, "pp"),
 ("Q3b.1 guard FLORES n1012 (chr)", 1012, 1, 3, 6, "chr"),
]
for lab, n, m, lo, hi, mode in rows:
    out = []
    for kind in ["sde", "tost", "tost1", "guard", "guardholm"]:
        if kind == "tost1" and m != 1:
            pass
        if kind in ("sde","tost","guardholm") and m == 1 and kind=="tost": pass
        try:
            a = sde(lo, n, m, kind); b = sde(hi, n, m, kind)
        except Exception as e:
            a=b=float('nan')
        if mode == "ratio":
            out.append(f"{kind}: {pct(a):.1f}-{pct(b):.1f}%")
        else:
            out.append(f"{kind}: {a:.3f}-{b:.3f}")
    print(f"{lab:38s} | " + " | ".join(out))
````


## 4. Could not check

- The reviewer's "Minor" SDE table (R2) is not in the repository. `reviews/` holds only the consolidated review. All SDE values here were recomputed from the stated assumptions.
- No timing data, pilot data, Nemotron data or human labels exist, so every planning SDE and every simulation is an assumption-based figure.
- The variance assumptions (`spec.md` §2.8, all [hypothesis]) were not checked against any measurement.
- Holm's and Hsu's procedures were not read (not in `literature/` or the folder). The statements about Holm's step-down are the standard result, labelled [hypothesis].
- The paired Gaussian model in §3 is a stand-in for binary scores; the planner-noise SD was chosen to give the spec's difference SD. It was not fit to data.
- The bootstrap behaviour of argmax-based statistics (the regret R) under ties is only checked by the simulations in §3.3.
- Results-schema column names were not checked against `results-schema.md`; the names in cross-file notes are proposals.
- Papers and the Language Confusion / ParallelBench numbers were not touched by this task.


## 5. Cross-file names and IDs (for the other tasks)

**New OD-n** (continuing the series; for `open-decisions.md`):

| ID | Item | Row | Needs Ciro? |
|---|---|---|---|
| OD-68 | Q2.3 part (i) per-language speed: own family m = 12, SDE row | 18 | yes |
| OD-69 | Q3a.4 labels: fixed top, α = 0.025/m, family m = 5 | 6 | yes (α) |
| OD-70 | Q3b.1: may a "not shown" guard result be adopted? | 4 | yes |
| OD-71 | E3a-2 calibration: grid fixed before the pilot, closest value in log, tie to smaller | 8 | yes (grid values) |
| OD-72 | Q3a.3 exposure: point estimate decides; main-run inputs | 9 | yes |
| OD-73 | Q2.1 floor: main-run inputs; MMLU-ProX chance clause dropped | 10 | yes |
| OD-74 | Freeze before pilot; priority order approved; pilot hold-out default; variance sources | 7, 8, 11, 15 | yes |
| OD-75 | Q3a.5 English cost level (anchor cells) | 16 | no |
| OD-76 | Dream corpus metrics: sum sufficient statistics over seeds | 17 | no |
| OD-77 | Q2.2 secondary (log(1 / content TPF)), not co-primary | 20 | no |
| OD-78 | Q2.4 words before EOS as numerator (DT3) | 21 | yes |
| OD-79 | Timing order, clocks and temperature recorded; DT1 expectation | 19, 22 | no |
| OD-80 | 5 pp flags: truncation imbalance (DT5), MMLU extraction asymmetry (DT6) | 23, 24 | yes |
| OD-81 | Leading whitespace stripped before the FLORES newline cut (DT7) | 25 | no |
| OD-82 | Q3b.3 SD with ρ = 0.3–0.5 | 26 | no |

**Collisions to resolve before phase 2** (grep of `task3-spec.md` and `task2-results-schema.md`): OD-68, OD-70 to OD-75 and OD-80 are used there for other items; OD-76 to OD-79 and OD-81 to OD-82 showed no clash. The orchestrator must assign ranges.

**Design threats:** DT1 (Q2.3 full canvas), DT2 (Q2.2 secondary), DT3 (EOS share), DT4 (timing order), DT5 (truncation flag), DT6 (extraction flag), DT7 (whitespace). These are the reviewer's T1–T7. The T-series stays with the shells.

**Pre-existing IDs whose text changes:** OD-5 (priority order: approved before the pilot, row 8), OD-10 (hold-out default, row 11), OD-29 (SDE: planning only; reach definitions, rows 2–3, 15), OD-33 (floor, row 10), OD-37 (Q2.4 numerator, row 21), OD-44 (exposure, row 9), OD-28 and OD-61 (Yes/No/Holm-TOST, rows 1, 3), OD-52 (guard, row 4), OD-53 (Q3b.2, row 13), OD-48 and OD-49 (Q3a.4, Q3a.5, rows 6, 16).

**Other files, short list** (details in the rows):
- `spec.md`: §2.7 (lines 168–178, 173 parenthetical, 178 ≤), §2.8 (rule 5 at line 248; table at 204–240; ρ row at 190), Q2.1 gate (296), Q2.3 (321–336), Q2.4 (329–346), Q2.9, Q3a.1, Q3a.3 (442–448), Q3a.4 (461–466), Q3a.5 (470–475), Q3b.1 (498–506), Q3b.2 (509–513), §11.4 (671), §12.3 (726–731), §13 H9.
- `shells.md`: line 5 (decision labels include the planning label), line 61 ("95% CI (Holm)"), line 250 ("Holm"), lines 289–290 (Q3b.1 and Q3b.2 labels).
- `results-schema.md` (needs a review, OD-65): planning verdict column separate from observed label; `variance_source`; `words_pre_eos` and EOS share; `run_index`, `order_seed`, `sm_clock_mhz`, `mem_clock_mhz`, `gpu_temp_c`, `power_state`, `engine`; `guard_state` (Q3b.1); `regret_label` (Q3a.5); `level_label` and per-planner `top_ahead` (Q3a.4); flags for DT3, DT5, DT6. Check existing names before adding.
- `deviation-log.md`: Part 1 gets the freeze SHA and the E3a-2 grid values; Part 2 gets the pre-approved branches (pilot stop, Q2.8 drop, floor exits, E3b not run).
- `decisions/`: no change needed. The D2 rule (CI90 inside ±δ) and the Q2.2 primary are already as decided; `decisions/02` §3 is consistent with the new text.


## 6. The edits, in the order they apply

The edits above are grouped by change. The order below is the order in which the scratch check applied them; the same edits, in the same order, reproduce `scratchpad/preregistration.patched.md`.

E01, E02, E03, E04, E05, E06, E07, E08, E09, E10, E11, E12, E13, E14, E15, E16, E17, E18, E19, E20, E21, E22, E23, E24, E25, E26, E27, E28, E29, E30, E31, E32, E33, E34, E35, E36, E37, E38, E39, E40, E41, E42
