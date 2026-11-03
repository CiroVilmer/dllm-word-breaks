# Fixes from the re-review of `spec-final/` (2026-11-02)

An independent re-review returned the verdict "ready after these fixes". Every fix is a text edit, with no design change and no new run.

Each owner edits only its files, appends rows to its `applied/taskN.md` log, and replies in at most 150 words. The orchestrator adds the rows to the revision log.

## Shared definitions

Every owner uses these exactly.

**Q3a.4 α.** Write it as 0.025 / (K − 1), where K − 1 is the number of comparisons made with the top planner.
- Write the label "[orchestrator's reading of Ciro's item 7 (Bonferroni across the comparisons with the top planner); confirmation pending]".
- The decision itself said 0.025 / 5.
- The percentile is the (100 × α)th, never a hard-coded "0.5th".

**Planners K per model for Q3a.4.** Derived from the applicability table in `decisions/01` §5; a default that equals another listed planner is counted once.

| Model | Planners | K | Note |
|---|---|---|---|
| Fast-dLLM v2 | threshold (the model default), top-k, factor, EB-Sampler, PARD, DUS | 6 | DUS applicability with sub-block 8 is unknown: if it does not apply, K = 5 |
| LLaDA | top-k (the low-confidence schedule is the model default), factor, EB-Sampler, DUS | 4 | — |
| Dream (tier 2) | top-k (the entropy schedule is the model default), factor, EB-Sampler, DUS | 4 | — |
| Nemotron (tier 2) | as Fast-dLLM v2 | — | — |

**Q3b.1 label name.** Use these three labels everywhere:
- "Yes, guard passed";
- "Yes, quality harm shown";
- "Yes, guard not shown".

**Decision references.** Cite Ciro's decisions as "Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item N)". Never use a bare "item N".
- Remove proposal-internal references that a reader cannot resolve, such as "Task 2 P21", "P22", "E13", "Task 3 §3" or "R2 M1".
- Cite instead the consolidated review's section (`reviews/2026-11-02-spec-claude-review.md` §1–§3.5) or the decision.

**Freeze SHA.** One destination: the approval line of `preregistration.md`. Other files point to it.

**F2.3** costs 19.5 h everywhere.

**LLaDA E3a-2 (49 h).** It stays inside the 192 h, and so inside the 725 / 733 / 778 h totals. Its status is "deferred to the cut discussion (OD-46); cut X2 removes it". Every file says this the same way.

## Task 1: `preregistration.md`

1. **Blocker.** The header must say exactly what Ciro approved: D1–D6 and the 23 items. Every other [proposed] item, including the gate values (the 0.5× floor, the 10 % exposure, the 70 % kernel share) and OD-28, OD-40, OD-49 and OD-54, still needs approval at the freeze (H9).
2. **Q3a.4.** Apply the shared α label and the K table.
   - Rewrite the simulation sentence with only the numbers of `applied/task1.md` S3 (4.9 / 0.6 / 0.2 %…), cited as "simulation on an assumed model".
   - Drop the 1.15 / 0.15 / 0.05 % set and the vacuous K = 2 "without Bonferroni" sentence.
3. **Q3b.1:** use the shared label name.
4. **Floor-gate label:** keep [proposed, OD-33] for the values, and say that "point estimates and no MMLU-ProX clause" are decided (item 4).
5. **Pilot stop rule:** Spanish, consistent with `spec.md`.
6. **References:** replace the R2 M-numbers with review sections.

## Task 3: `spec.md`

1. §2.8 (around lines 247–253): replace the old SDE recomputation rule with a pointer to `preregistration.md` §4 and §4.2.
2. Q3a.4: apply the shared α label, the (100 × α)th percentile and the K table.
3. Q3b.1: use the shared label name.
4. Floor gate (around line 300): [decided] only for the point estimates and the removed MMLU-ProX clause; the values stay [proposed, OD-33].
5. LLaDA E3a-2: use the shared wording.
6. **Minor fixes:**
   - "X1–X19" becomes "X1–X20";
   - the cut options live in `open-decisions.md` §4, not §3 (lines 26 and 786);
   - F2.3 is 19.5 h;
   - the pilot stop rule is Spanish only (line 680);
   - the freeze SHA has the single destination above (line 682);
   - H10 has the same status as in `open-decisions.md`;
   - add ParallelBench's binary grammar score to §2.6 (schema column 160, OD-87);
   - add the Q2.8 main SDE row (ρ 0.3–0.5) to the SDE table, with ρ = 0 as sensitivity;
   - Q3a.4 IFEval: use one rounding, the same as `preregistration.md`;
   - line 220 is missing a cell;
   - line 330 has a garbled sentence;
   - Peng (line 356): restore the hedge ("when the batch size is small (e.g., batch size of 2…)");
   - `count.py:21` becomes `count.py:16` (the class line);
   - every "item N" follows the shared reference format.
7. **§10, harness work:** add the requirement that the HF `generate` timing path (`src/dllm_planners/speed/ar.py`) saves output ids. Today it discards them (`ar.py` lines 326–334), so seconds per word for the primary AR path would have no data.

## Task 4: `shells.md` and `open-decisions.md`

1. **Q3b.1:** use the shared label name in the shells.
2. **Open rows for the parts of partly decided ODs that are still [proposed]:**
   - OD-33 and OD-44 (gate values);
   - OD-34 (Q2.3 benchmarks; timing each item once);
   - OD-35 (G as primary);
   - OD-37 (Q2.4 labels and crossover);
   - OD-48 (cost levels and interpolation).

   This makes "every non-decided item is listed" true.
3. **OD-46:** use the shared LLaDA E3a-2 wording, not "not budgeted".
4. **Stale notes:**
   - remove the "§7 still pending" notes (around lines 3, 7, 17, 30, 33, 37–40, 50–52, 76, 85 and 234) and "Task 1 E13 text must be corrected";
   - the `decisions/04` §2 erratum is applied (`decisions/04-benchmarks.md:36`), so close it;
   - OD-93 and OD-72: record what Task 2 decided (`gpu_sm_clock_mhz` and `gpu_mem_clock_mhz` added; `power_state` skipped; `run_index` = `timing_order`; `order_seed` lives in the manifest).
5. **Definitions:**
   - define OD-5 (it was in `spec-claude/open-decisions.md`; restore its text), or note that it is retired;
   - add an OD entry for `spec.md` §12.4, which is [agent's call].
6. **Sensitivity:** align it with `spec.md:704`, which has the recomputed numbers (611 h and the others).
7. **Shells:**
   - F2.3 must show per word **and per token**, because `decisions/05` asks for both;
   - remove the "[Task 2 P21]" and "[Task 2 P6]"-type references;
   - the Q3a.4 shell uses the shared α label and the K table.
8. **H10:** the same status as in `spec.md`.

## Task 5: `deviation-log.md` and `paper-numbers-check.md`

1. **Revision log, rows about Q3a.4 α:**
   - mark the rows that say 0.025 / 5 (around rows 25, 110 and 141) as "superseded by the K − 1 row";
   - relabel the K − 1 rows (around rows 40 and 199) with the shared α label ("orchestrator's reading…, confirmation pending"), not "approved by Ciro".
2. **Row 135:** OD-5, consistent with Task 4's choice (restored or retired).
3. **LLaDA Table 8, Math 42.2 at block 32** (around row 212, and wherever `paper-numbers-check.md` cites it): the PDF text extraction pairs 42.2 with block length 8 (78.6 GSM8K). Check it yourself in `literature/pdfs/2502.09992-llada.pdf` (Table 8 and its surrounding text).
   - Mark the claim "confirmed", "corrected", or "not confirmable from the text", and give the value as found.
   - If it is wrong, say so. `decisions/03` §4 has the same claim; the orchestrator fixes that file.
