# Ciro's decisions on the phase-1 proposals (2026-11-02)

Ciro approved every recommendation below on 2026-11-02 ("Si, lo apruebo"). The numbers follow `00-decisions-for-ciro.md`. In the deviation log, write "approved by: Ciro, 2026-11-02".

## Before applying

- **OD numbers:** use Task 4's mapping, §1 of `task4-shells-and-open-decisions.md`.
- **Design threats:** they are DT1–DT7 everywhere.

## The 23 items

1. **Before the pilot,** approve:
   - which values the pilot may set (Task 1's list);
   - the order of budget cuts;
   - that the pilot's items are held out of the main analysis, so each n drops by 50.

   All of these are approved as written.
2. **E3a-2 cost target:** 0.292 forwards per token.
   - The grid values of each planner are **not** chosen here. They stay open in `open-decisions.md` and must be fixed before the pilot.
   - Use Task 1's grid rule: the closest value in log space; ties go to the smaller one.
3. **Exposure gate:**
   - It has a zone with a default: E3b runs for a model unless the upper bound of the 95 % CI of Spanish exposure at k = 4 is below 10 % (Task 3 P22, as D5 says).
   - This resolves CONFLICT-1. Task 1's "point estimate alone" text is replaced.
4. **Floor gate:** use point estimates on the main runs, and delete the MMLU-ProX clause.
5. **Q2.3 part (i)** is a decision rule with its own family. This resolves CONFLICT-2: the Spanish-vs-English interaction stays primary (OD-35), and part (i) gets its own family and SDE row.
6. **Q3b.1 guard:**
   - "Not shown" means the planner is not adopted, and no quality claim is made.
   - The guard's reach is one-sided and unadjusted.
7. **Q3a.4:** the top planner is fixed from the full sample. Each other planner is tested one-sided at α = 0.025 / 5 (Bonferroni across the comparisons with the top planner). This repairs D4.
   - **Clarified and confirmed by Ciro (2026-11-02):** α = 0.025 / (K − 1), with K − 1 the number of comparisons actually made: 5 for Fast-dLLM v2, 3 for LLaDA.
8. **Q3a.5:** fix the planner choice from the full sample, as in D4, not re-selected in every resample.
9. **ρ for planning:** 0.3–0.5 is the main value; ρ = 0 is a sensitivity analysis. This resolves CONFLICT-4.
10. **Dream timing:** seed 0 only. The reason: in full diffusion the forwards per item are fixed by design. That one seed is enough for wall-clock time is a hypothesis.
11. **F2.3 forced-length timing:**
    - Include it in the cost table at 100 items per language, about 19 h.
    - List it among the cut options.
12. **Q2.6 kernel share:** sum the kernel durations, as decided, and record the overlap. Switch to the union only if a profile shows the overlap is material.
13. **Tokens per word:** a canonical re-tokenization of the output text, with one rule for every model. Report the gap to the generated tokens as a diagnostic.
14. **Q2.4 numerator:** the decided one, the words of the forced-length output. The pre-EOS count is a sensitivity analysis. This resolves CONFLICT-3: fix Task 1's outcome text.
15. **Two warning flags:** add both, the truncation gap and the MMLU-ProX extraction gap (≥ 5 points). Neither changes a label.
16. **LLaDA tokens per word:**
    - **Correction (orchestrator, 2026-11-02, after approval):** 1.771 / 1.073 are **not measured** by this project. They are reported by the internal document `ref-main-idea` (§2.2, Table 1) and were not re-measured; see `vault/10-research/concepts/fertility.md`. Cite them as "reported, not re-measured".
    - Cite these values (1.771 es, 1.073 en) with their definition and source.
    - Note that `decisions/04` §2 gave planning estimates (1.92 / 1.26) made with another method; the orchestrator writes that erratum.
    - Q0.1 measures it again.
17. **Deviation log:**
    - Accept Task 5's replacement rows: the incomplete isolation, the two attempts, and LLaDA's pure-diffusion reason.
    - Dream's top-k 50 stays as a labelled harness default, open (OD-14).
18. **Unlabelled items of `decisions/03`:**
    - **Confirmed now:** (b) porting the v1 cache is out of scope; (c) Dream and Nemotron are tier 2 for E3; (d) the excluded-model list.
    - **Deferred to the cut discussion:** (a) LLaDA E3a-2 "if budget allows"; (e) the HF continuous-batching AR curve.
19. **Planner names:** use the `results-schema.md` names, with `published-only` for count rules that are not mapped. Write the clash with ADR-0001 into the spec. No ADR now.
20. **Ordering rule:** it is a third planner axis, with its own column.
21. **DUS, SetCommit and PARD:** `published-only` until their grouping family is checked.
22. **Deferred** to the cut discussion:
    - the union stop-set run;
    - the continuous-batching curve;
    - where the Dream sweep stops;
    - the cut list X1–X19.

    No new runs now.
23. **Columns and dataset label:**
    - (a) Add only the columns that a shell or a rule needs; Task 2 decides which.
    - (b) The spec describes `datasets/es-handwritten-v1.jsonl` accurately: its author is Claude Code. The dataset file itself is not touched here.
