# Proposal task 4: `spec-final/shells.md` and `spec-final/open-decisions.md` (phase 1, 2026-11-02)

- **Covers:** `spec-final/shells.md` and `spec-final/open-decisions.md`. Also the phase-2 numbering for all five proposals: §1 maps every provisional OD number of Tasks 1, 2, 3 and 5 to its final number, and lists the design-threat renames (DT1–DT7). `00-decisions-for-ciro.md` (same folder) lists every "needs Ciro" item.
- **Review IDs handled:** D1, D2, D3, D4, D5 and D6 (applied in both files); review §1 (decided items); review §2 (errata: none in these two files); review §3.1 (labels; the seven plot shells with no legend line, plus F2.7 which the review did not list; "95% CI (Holm)"; the "A1…" clash); review §3.3 (column names for F2.6, F2.7/Q2.5, T0.1 text source and T3b.2, and the Dream rows of D1); review §3.5 (planner naming, in `open-decisions.md`); the review's open-decision list (review §3.1, decisions/03 unlabelled items; review §3.5 planner naming).
- **Status:** phase-1 proposal. Nothing in `spec-final/`, `decisions/`, `spec-claude/` or any other file was edited. Not committed. Not reviewed by a human.
- **Labels in this proposal:** every factual claim about the code, the papers or the decision files was read in the source (file:line given). Cost figures are Task 3's reconstruction (its §3), which reproduces the spec's own table; they are [hypothesis]. Nothing here is measured.
- **How phase 2 applies this (full replacement, not edits).** More than half of the lines of `shells.md` change, and `open-decisions.md` is re-ordered in §3, so both files are proposed as full replacements:
  - `shells.md`: the new text is Appendix A. Old file: `spec-final/shells.md`, 325 lines, sha256 `1ce62b4bade18b35762c04f6d1a5212996f83b9b353d046247fa2b1ae45f827f`.
  - `open-decisions.md`: the new text is Appendix B. Old file: `spec-final/open-decisions.md`, 174 lines, sha256 `242f285e6214adb664f0475ec6d7fa21bcfe7b1af28460073632bab36aa8c259`.
  - Phase 2 checks both sha256 values before it replaces either file. Every row ID of the old `open-decisions.md` still exists in Appendix B (OD-29 and OD-61 are kept as closed rows), so references from `spec.md`, `preregistration.md` and `results-schema.md` keep resolving.
  - The new texts were validated by script before this file was assembled: every `OD-n` referenced is defined once; no bare `T1`–`T7`; the label strings of Tasks 1 and 3 appear; every backticked column name is a `results-schema.md` name or a Task 2 name; table rows have consistent column counts; no "95% CI (Holm)".

## 1. OD mapping, substitution rule and DT rename (the phase-2 mapping; at the top, as requested)

### 1.1 OD numbers

Tasks 1 and 3 used OD-68 upward for different items. Task 2 used no numbers, and Task 5 used only existing numbers. Final numbers continue after OD-67. Where a provisional item is the same decision as an existing OD, it amends that OD; where two tasks proposed the same decision, both map to one final number.

| Task | Provisional ID | Item (short) | Final | Kind |
|---|---|---|---|---|
| 1 | OD-68 | Q2.3 part (i), per-language speed decision | OD-68 | new |
| 1 | OD-69 | Q3a.4 labels: fixed top, α = 0.025/m | OD-48 | amends OD-48 |
| 1 | OD-70 | Q3b.1: adoption under "not shown" | OD-52 | amends OD-52 (guard) |
| 1 | OD-71 | E3a-2 calibration grid fixed before the pilot | OD-70 | new (merged with Task 3 OD-78) |
| 1 | OD-72 | Q3a.3 exposure: point estimate; main-run inputs | OD-44 | amends OD-44 (merged with Task 3 OD-76) |
| 1 | OD-73 | Q2.1 floor: main-run inputs; MMLU-ProX clause dropped | OD-33 | amends OD-33 |
| 1 | OD-74 | Freeze; priority order; pilot hold-out; variance sources (bundle kept whole) | OD-69 | new (renumbered; bundle kept whole) |
| 1 | OD-75 | Q3a.5 English cost level (anchor cells) | OD-49 | amends OD-49 |
| 1 | OD-76 | Dream corpus metrics: sum sufficient statistics over seeds | OD-15 | amends OD-15 (merged with Task 2 P12) |
| 1 | OD-77 | Q2.2 secondary: log(1 / content TPF) | OD-71 | new |
| 1 | OD-78 | Q2.4 words before EOS (DT3) | OD-37 | amends OD-37 (CONFLICT-3) |
| 1 | OD-79 | Timing order, clocks, temperature; DT1 expectation | OD-72 | new |
| 1 | OD-80 | 5 pp flags: truncation (DT5), MMLU extraction (DT6) | OD-73 | new |
| 1 | OD-81 | Leading whitespace before the FLORES cut (DT7) | OD-74 | new |
| 1 | OD-82 | Q3b.3 SD with ρ = 0.3–0.5 | OD-75 | new (merged with Task 3 OD-77) |
| 3 | OD-68 | Dream timing seed for Q2.3 and Q2.4 | OD-34 | amends OD-34 |
| 3 | OD-69 | Fast-dLLM v2 primary timing point (`V2-t0.9` vs `V2-t0.9-sbc`) | OD-76 | new (merged with Task 2 P24) |
| 3 | OD-70 | LLaDA E3a-2 "if budget allows" (`decisions/03` §1) | OD-46 | amends OD-46 |
| 3 | OD-71 | Fast-dLLM v1 KV-cache port out of scope (`decisions/03` §2) | OD-77 | new |
| 3 | OD-72 | E3 tiers: Dream and Nemotron tier 2 (`decisions/03` §1) | OD-78 | new |
| 3 | OD-73 | Excluded-model list (`decisions/03` §1) | OD-79 | new |
| 3 | OD-74 | Optional HF continuous-batching AR curve | OD-80 | new |
| 3 | OD-75 | Planner naming (`top-k` / `TopK` / `top-k-schedule`) | OD-81 | new (split, see next rows) |
| 3 | OD-75 (part) | Ordering score as a third axis | OD-82 | new (split) |
| 3 | OD-75 (part) | DUS, SetCommit, PARD family mapping | OD-45 | amends OD-45 |
| 3 | OD-76 | Q3a.3 exposure gate human-zone default | OD-44 | merged with Task 1 OD-72 |
| 3 | OD-77 | ρ for the planning SDE of the DiD rows | OD-75 | merged with Task 1 OD-82 |
| 3 | OD-78 | E3a-2 budget calibration target (0.318 or 0.292) | OD-70 | merged with Task 1 OD-71 |
| 3 | OD-79 | F2.3 forced-length timing (about 19 h) | OD-84 | new |
| 3 | OD-80 | Dream batch sweep: OOM batch and cost | OD-85 | new |
| 3 | OD-81 | `bench.py plan` fallback mismatch | OD-86 | new |
| 3 | OD-82 | Q3a.5 regret selects planners inside each resample | OD-83 | new |
| 3 | OD-83 | Guard reach: unadjusted or Holm (m = 4) | OD-52 | merged with Task 1 OD-70 (guard) |
| 2 | P16 (no number) | `gpu_kernel_s`: sum or union | OD-88 | new |
| 2 | P3 (no number) | tokens per word: canonical or generated tokens | OD-89 | new |
| 2 | P11 (no number) | union stop-set for `QW-ar` | OD-17 | amends OD-17 (deferred; a run) |
| 2 | P12 (no number) | Dream seeds: sum rule | OD-15 | merged with Task 1 OD-76 |
| 2 | P17 (no number) | pilot set as one seeded list | OD-69 | merged with Task 1 OD-74 |
| 2 | P20 (no number) | `published-only`; top-k naming clash | OD-81 | merged |
| 2 | P24 (no number) | `V2-t0.9-sbc` has no quality run | OD-76 | merged |
| 2 | §6 (no number) | `grammar_binary_ok`: Spanish rule set not checked | OD-87 | new |
| 2 | §5 (no number) | `out_text` and `bw_detail` size in the CSV | OD-58 | amends OD-58 |
| 2 | §5 (no number) | columns requested by Task 1 but not defined by Task 2 | OD-93 | new |
| 5 | P19 (no number) | LLaDA tokens per word: measured vs `decisions/04` §2 | OD-90 | new |
| 5 | P23 (no number) | Claude run configuration in the deviation log | OD-91 | new |
| 5 | P24 (existing OD-14) | Dream top-k 50 applied by the harness | OD-14 | amends OD-14 |
| 5 | P25 (no number) | LLaDA pure-diffusion setting reason in the deviation log | OD-18 | amends OD-18 |
| 5 | X13 (no number) | FLORES+ split sizes unverified | OD-3 | amends OD-3 |
| 5 | X14 (no number) | PARD family | OD-45 | amends OD-45 |
| 5 | X16 (no number) | `es-handwritten-v1.jsonl` source field | OD-92 | new |
| 4 (this file) | — | D1–D6 closed (§0 of the file); OD-29 and OD-61 closed by D2 | OD-29, OD-61 | closed rows |
| 4 (this file) | — | OD-10 (amended), OD-11 and OD-53 (amended labels) kept | as before | amended text |

The new numbers used are OD-68 to OD-93. Numbers OD-68 to OD-93 are each used once; no number is reused for another meaning. Existing numbers OD-4, OD-11 and OD-14 keep their meaning.

### 1.2 Substitution rule for phase 2

- Replace each provisional ID in the source proposal's own text with its final number, in **one pass per source file**, using the mapping above for that task only. Do not chain replacements: Task 1 OD-70 is not Task 3 OD-70, and the same string means different things in the two proposals.
- Read the "merged" and "split" rows as: the provisional ID's text is kept, and its final number is the one shown for that item.
- Task 1 OD-74 is a bundle (freeze, priority order, hold-out, variance sources). It keeps one number (OD-69) for all of them.

### 1.3 Design threats: DT1–DT7 everywhere

The review's seven threats are called T1–T7. They collide with the shell prefix T (T0.1, T2.1, …). The rename (proposal §1 of Task 1 already uses DT names in its sections) is:

| Review | Design threat | Meaning |
|---|---|---|
| T1 | DT1 | Q2.3 in full-canvas pairs is set by the cap and k |
| T2 | DT2 | Q2.2's "Yes" mixes three factors (log(1 / content TPF) is secondary) |
| T3 | DT3 | the forced length runs past EOS (share of tokens past EOS) |
| T4 | DT4 | the timing order is randomized or interleaved |
| T5 | DT5 | truncation-imbalance flag at 5 pp |
| T6 | DT6 | MMLU-ProX extraction-asymmetry flag at 5 pp |
| T7 | DT7 | leading whitespace stripped before the FLORES newline cut |

Hits in the proposals and in the two files, by file:line (each is to be renamed where it refers to a design threat; the rest is listed as not renamed):

| File | Lines | Renamed to |
|---|---|---|
| `task1-preregistration.md` | 5, 16 (`T2` in the rejected-findings sentence), 18 (`T1`, `T7` in the sentence "named DT1–DT7 here"), 42–48 (review ID column of P19–P25), 960, 966, 970 (E06 heading "T1, T3, T4, T5, T6"), 1001–1012 (P20, E10), 1029–1036 (P21), 1059 (P22), 1073–1083 (P23, E36), 1101–1111 (P24, E37), 1129–1139 (P25, E35) | DT1–DT7 in the review-ID column and headings. Lines 1360 and 1371 (`"T5 regret=delta"`, `"T0 tie"`) are simulation scenario labels and are **not** renamed. Line 1624 maps the names and is kept. |
| `task2-results-schema.md` | 35, 344 (`T7`, the FLORES cut), 549 (`review T4`), 623–632 (P23 heading and bullets `T1`–`T7`), 736, 738, 753, 754 (the "Feeds" column: `T7`, `T4`) | DT names |
| `task3-spec.md` | 4, 33, 475–489 (P20 heading and bullets), 833 | DT names. Line 479 mentions the collision: remove the sentence that offers renaming as an option, since the rename is now decided. |
| `task5-numbers-and-deviations.md` | none | none |
| `shells.md` (Appendix A) | none (no bare T1–T7) | the shells use DT names where they cite a threat (T2.1 footer, T2.2 footer, F2.5, T3a.2) |
| `open-decisions.md` (Appendix B) | none | DT names |

### 1.4 Other IDs used by other tasks

- The review's `decisions/` IDs (D1–D6) are unchanged.
- The one-shot's IDs (`Q…`, `T…`, `F…`, `E…`) are unchanged. New shell IDs: none.
- The cost labels: Task 3 renames A1–A8 to CM1–CM8 in `spec.md` §12.1. `open-decisions.md` §4–§5 use A1–A9 only for the arguments of §5; the references to "A8" in §4 and §5 of the one-shot file refer to §5 here.

## 0. Summary for the orchestrator

- **Verdicts (this file's 38 rows):** 32 accept (one with a flag, S20), 5 modify, 1 reject as applied to this file (S26, the review's "A1…" clash). No finding is rejected outright. Priority: A 26, B 11, one rejected row without priority (exact counts in §2).
- **Needs Ciro:** 13 rows of this file (S8, S19, S20, S22, S23 and O2–O9). Each is one of items 1–23 in `00-decisions-for-ciro.md`: the pre-pilot settings (items 1–2), the exposure gate (3), the floor gate (4), Q2.3 part (i) (5), the guard (6), α (7), Q3a.5 re-selection (8), ρ (9), the Dream timing seed (10), F2.3 timing (11), the kernel share (12), the tokens-per-word basis (13), the Q2.4 numerator (14), the 5 pp flags (15), LLaDA tokens per word (16), deviation-log wording (17), the decisions/03 unlabelled items (18), planner naming and the ordering axis (19–21), deferred runs and cuts (22), and schema and data labels (23).
- **Phase-1 conflicts found in the other proposals, not resolved here (listed in Appendix B §1):** CONFLICT-1 (Task 1 P9 removes the exposure human zone; Task 3 P22 keeps a default; D5's wording supports Task 3). CONFLICT-2 (Task 1 P18 makes Q2.3 part (i) a decision; OD-35 makes the interaction the primary). CONFLICT-3 (Task 1's Q2.4 outcome text (E13) defines words/s by pre-EOS words, while its own P21 keeps the decided numerator). CONFLICT-4 (Task 1 P26 vs Task 3 P17 on whether ρ needs Ciro). Task 1's OD table (`OD-78` "yes") and its change table (P21 "no") disagree on Ciro's involvement.
- **Rejected findings:** none outright. Rejected as applied to these files: the review's "A1…" clash (review §3.1) — `open-decisions.md` §5 keeps A1–A9 and the cost labels are renamed CM1–CM8 by Task 3 P13, so no duplicate remains.
- **Cross-file names and IDs** for the other tasks: §1 (mapping table, substitution rule, DT renames) and §4.
- **Not checked:** see §5. The main gaps: the cost of the re-computed items other than those Task 3 recomputed; the Spanish rule set for `grammar_binary_ok`; the numbers that depend on the pilot.

## 2. Change table

Files: S = `shells.md`, O = `open-decisions.md`.

| # | Review ID | Verdict | Priority | Needs Ciro? | One-line summary |
|---|---|---|---|---|---|
| S1 | D1 | accept | A | no | F2.2 gets a Dream panel (`DR-k2` vs Qwen2.5-7B, Dream route), the Dream sweep's encodings and its OOM and crossover reading |
| S2 | D1 | accept | A | no | T2.2 gets Dream rows at B = 1 and at B = max; the AR rows get the Dream route (`prompt_route`) |
| S3 | D1 | accept | B | no | F2.6 shows the Dream canvas forward at its largest batch |
| S4 | D2 | accept | A | no | Conventions: labels as `preregistration.md` §2.2 (Yes, No, No (effect below δ), Reverse, Inconclusive); CIs labelled unadjusted; "95% CI (Holm)" removed (shells.md:61) |
| S5 | D2 | accept | A | no | The planning verdict is its own column (T2.1, T3a.1) and a footer item; it never changes a label |
| S6 | D3 | accept | A | no | F3b.1: Q3b.1 in its three guard states, with plan changes for each; "(the known adjacency effect)" removed (shells.md:290) |
| S7 | D4 | accept | A | no | F3a.3 and T3a.3: the top planner fixed from the full sample; per-level labels "unique best", "tied within δ", "top ahead", "inconclusive", "not reached"; Q3a.5 labels in their exclusive order |
| S8 | D5, CONFLICT-1 | modify | A | **yes** | T3a.2 gate: the rule is the point estimate of `preregistration.md` Q3a.3, pending OD-44; the human-zone wording is kept out of the shell |
| S9 | Task 1 P13 | accept | A | no | F3b.1: Q3b.2 labels in Task 1's ordered, exhaustive list (replaces shells.md:290 and the "Yes" line) |
| S10 | Task 1 P14, P12 | accept | A | no | F2.2 and F2.4: Q2.4 labels (AR faster / equivalent / dLLM faster / unresolved) and the Q2.9 single contrast (m = 1, OD-62); each question names θ and its Yes side |
| S11 | Task 1 P5 | accept | B | no | T2.2 footer and Q2.6 labels: passes / borderline / overhead-bound on the two-sided CI95, stated as by design (OD-40) |
| S12 | Task 2 P5, P14 | accept | A | no | T2.1 companion: `grammar_binary_ok` (secondary; OD-87) and `grammar_matches` per 100 `out_words` |
| S13 | Task 2 names | accept | A | no | T0.1, T2.1, T2.2, T3a.2, T3b.1, F2.5 use `results-schema.md` names (text source, tokenizer, engine, truncation, exposure, shortfall, `tpf_content`, `nfe_total`) |
| S14 | Task 2 P6, P7, P9, P21, P22 | accept | A | no | F2.3 (`prefill_s`, `decode_s`, `engine`); F2.6 (per-phase FLOPs, bytes and CUDA times); F2.7 (`subwindow_nfe`, `out_tokens_content`); T3a.2 (`exp_multipiece_words`); T3b.2 (fields of `bw_detail`) |
| S15 | Task 3 P10; Task 2 P24; `decisions/05` | modify | A | no | F2.1: one point each for Fast-dLLM v2 and Nemotron at τ = 0.9 only; the Fast-dLLM v2 point is `V2-t0.9` (cache off; OD-76); `V2-t0.9-sbc` is not plotted here |
| S16 | review §3.1 | accept | B | no | Legend lines on F2.3, F2.4, F2.5, F2.6, F2.7, F3a.1, F3a.3, F3b.1. The review listed seven; F2.7 was missing from its list |
| S17 | Task 1 P20 (DT2) | accept | B | no | F2.5: DT2 secondary row group (es − en contrast of log(1 / content TPF), no label; OD-71) |
| S18 | Task 2 P3, P4 | accept | A | no | T0.1: one tokens-per-word definition (`retok_tokens` ÷ `out_words`), text sources as schema values; F2.5 forwards per word pooled (Σ NFE ÷ Σ words) |
| S19 | Task 1 P18 | modify | A | **yes** | T2.2: Q2.3 split into column (i) per-language label (withheld until OD-68) and column (ii) es−en label (primary, OD-35) (CONFLICT-2) |
| S20 | Task 1 P21, E13 | accept (flag) | A | **yes** | F2.2 footer and T3a.2: DT3 (share of forced tokens past EOS) as a derived footer value; the Q2.4 definition is pointed to `preregistration.md`, not restated (CONFLICT-3) |
| S21 | Task 1 P19, P22 | accept | B | no | T2.2 footer: DT1 expectation for full-canvas cells; DT4 timing order, clocks and temperature from schema names |
| S22 | Task 1 P23, P24 | accept | B | **yes** | T2.1 footer: DT5 and DT6 flags at 5 pp, change no label (OD-73) |
| S23 | Task 2 P16 | accept | A | **yes** | T2.2 `gpu_kernel_share`: the numerator is the sum as decided, with `gpu_kernel_overlap_s` as the check; the sum-or-union choice is OD-88 |
| S24 | DT rename | accept | B | no | The shells use DT names where a design threat is cited |
| S25 | Task 2 (F2.7 optional) | accept | B | no | F2.7: the HF continuous-batching curve is [proposed, optional] (OD-80), not [decided] |
| S26 | review §3.1 (labels) | reject (this file) | — | no | "the 'A1…' labels are used twice": the open-decisions §5 list (A1–A9) has no duplicate; the cost labels clash is removed by Task 3 P13 (CM1–CM8) |
| O1 | D1–D6 | accept | A | no | §0 records the decided items and closes OD-29 and OD-61 (D2); D1: no CONFLICT-n remains |
| O2 | D1, CONFLICT-1 to 4 | accept | A | **yes** | §1: the D1 row; the four phase-1 conflicts (CONFLICT-1 to 4) |
| O3 | Task 1 P8, P11; Task 2 P17; Task 3 P22 | accept | A | **yes** | §2 blockers: the freeze (D5); OD-69 (pilot-settable values, priority order, hold-out); OD-70 (E3a-2 grid) |
| O4 | Tasks 1, 2, 3 | accept | A | **yes** | §3.1: the new items OD-68, OD-71 to OD-77, OD-79 (on the next rows), OD-83 to OD-89 in importance order |
| O5 | Tasks 1, 3 | modify | A | **yes** | §3.1 amended items: OD-44, OD-52, OD-33, OD-48, OD-49, OD-37, OD-34, OD-15, OD-35, OD-10, OD-11, OD-53, OD-40, OD-28 |
| O6 | Task 3 P34; Task 2 P20 | accept | A | **yes** | §3.2: the three naming questions (OD-81 `top-k` / `TopK` / `top-k-schedule`; OD-82 the ordering axis; OD-45 family mapping) with ADR-0001 and `count.py` cited |
| O7 | `decisions/03` unlabelled items | accept | A | **yes** | §3.3: LLaDA E3a-2 (OD-46), v1 cache port (OD-77), E3 tiers (OD-78), excluded models (OD-79), optional AR curve (OD-80) |
| O8 | Tasks 3, 5 | accept | A | **yes** | §3.3: OD-90 (LLaDA tokens per word) and OD-76 (V2 timing point); OD-85 (Dream OOM and cost) |
| O9 | Tasks 2, 5 | accept | B | **yes** | §3.4: OD-86 (bench fallback), OD-87 (grammar rule set), OD-91 (Claude run configuration), OD-92 (dataset label), OD-93 (schema columns); OD-58 extended |
| O10 | Task 3 §3, §5 | modify | A | no | §4: budget figures updated (OD-1 729–774 h; X10 saves 37 h, 43 h remain; A8 about 80 h; Dream sweep 4.2 / 9.0 / 18.7 h; F2.3 +19 h; calibration −16 h; V2 sensitivity −117 h; X19 includes the sweep; X14 before the pilot only); D1 cost stated |
| O11 | Task 3 §5 | accept | B | no | §5: A8 (about 80 h), A6 (Dream sweep 4.2 h), A9 (OD-68) |
| O12 | review §4 | accept | B | no | §6: costs not recomputed for X1, X3–X5, X7, X9, X11, X13; Nemotron Table 5 and LLaDA Table 8 status from Task 5 |

Counts. S (`shells.md`): 26 rows; 22 accept (S20 with a flag), 3 modify (S8, S15, S19), 1 reject as applied (S26). O (`open-decisions.md`): 12 rows; 10 accept, 2 modify (O5, O10). Total 38 rows: 32 accept, 5 modify, 1 reject. Priority A: 26; B: 11; S26 has none.

Needs Ciro: 13 rows (S8, S19, S20, S22, S23, O2 to O9); the items are 1–23 of `00-decisions-for-ciro.md`.

## 3. Changes, one section each

### S1 (D1): Dream in F2.2

**Evidence checked.** `decisions/04-benchmarks.md:140` ("the LLaDA and Dream batch sweeps (B from 1 until OOM on the L4)") and `:146` (the rejected cut "no batch sweep beyond B = 1 … for LLaDA and Dream" with Ciro's reason); `decisions/01` Q2.4 (third pair: "Dream vs Qwen2.5-7B as a second full-canvas sweep"); `decisions/03-models.md:21` (Dream row: "the Q2.4 batch sweep (its speed points, §2)"). `shells.md` F2.2 at the old version has two column pairs and no Dream panel (`shells.md:86`). Task 2 P10 and Task 3 P2 agree on the three pairs.

**Exact edit.** Full replacement (Appendix A, F2.2). The F2.2 panel row now has three pair columns, the Dream encodings, and the OOM and crossover readings (Appendix A, F2.2 "Panels" and "Plan change"). The old text quoted for the verification is the panel line:

```old (shells.md:86)
- **Panels:** columns = pair (Fast-dLLM v2 vs Qwen2.5-7B; LLaDA vs Llama-3-8B); rows = words/s, tokens/s; a second figure for the FLORES prompt bucket if run.
```

**Cross-file effects.** `spec.md` Q2.4 and Q2.3 (Task 3 P2); `results-schema.md` Dream rows (Task 2 P10). The Dream sweep's cost is in §4 of Appendix B (4.2 h at B ≤ 4, already in the 721 h base).

### S2 (D1): Dream rows in T2.2

**Evidence checked.** `shells.md:152` (old) had one row "Dream k = 2 / k = 4 | our loop | es / en | 1 | … | —" and no B = max row. Task 2 P10 requires `batch_id`, `sample_seed` empty at B > 1, and `batch_nfe` for Dream rows.

**Exact edit.** Full replacement (Appendix A, T2.2): Dream k = 2 at B = 1 and at B = max; Dream k = 4 at B = 1; two AR rows labelled by `prompt_route` (Fast-dLLM v2 and Dream routes). The old row:

```old (shells.md:152)
| Dream k = 2 / k = 4 | our loop | es / en | 1 | | | | | | | | | | — | |
```

**Cross-file effects.** `results-schema.md` `prompt_route` (existing name) and `batch_id` (Task 2 P1, P10).

### S3 (D1): Dream at the largest batch in F2.6

**Evidence checked.** `shells.md:132–136` (old F2.6) lists the points at batch 1 and at the largest batch; Dream is in the points list only at B = 1.

**Exact edit.** Full replacement (Appendix A, F2.6, "Encodings"). Adds "Dream canvas forward at B = 1 and at its largest batch (D1)".

### S4 (D2): labels, CIs and "95% CI (Holm)"

**Evidence checked.** `shells.md:5` (old) lists the labels as `yes`, `no`, `no (effect below δ)`, `reverse`, `inconclusive`, `cannot decide at this n`, `not run (gate)`. The Task 1 label set is in `preregistration.md` §2.2 (Task 1 P1: Inside, Yes, Reverse, Inconclusive; "No (Holm-TOST sensitivity)"). `shells.md:61` (old) uses "95% CI (Holm)", which Task 1 P29 removes from all files.

```old (shells.md:5)
> - **Common conventions** [proposed: spec-writer, OD-59]: es is drawn in one fixed color and en in another throughout; dLLMs as filled markers and AR as hollow markers; 95% bootstrap CIs as error bars or bands; every figure footer names the GPU (L4), dtype (bf16), batch size, decoding (greedy, or "Dream sampled T 0.1, 2 seeds"), the commit SHA and the CSV it was built from. Decision labels are `yes`, `no`, `no (effect below δ)`, `reverse`, `inconclusive`, `cannot decide at this n`, `not run (gate)`.
```

```old (shells.md:61)
- **Yes:** the es − en contrast's 95% CI (Holm) is entirely below 0 on MMLU-ProX or FLORES: the dLLM loses more against its AR in Spanish.
```

**Exact edit.** Full replacement (Appendix A, conventions block and T2.1 readings). The new "Yes" reads "Holm-adjusted p < 0.05 with the estimate below 0"; the "No" reads "the 90% CI (unadjusted)… inside ±5 pp"; the label set is those of §2.2.

**Cross-file effects.** `preregistration.md` §2.2 (Task 1 P1); `results-schema.md` planning column (OD-93).

### S5 (D2): the planning verdict as its own column

**Evidence checked.** Task 1 P2 and P3: "cannot decide at this n" never overrides a label and is printed beside it; the §4 table columns are "SDE, Holm (n − 50)", "'No' reach, unadjusted CI90 (primary)", "Holm-TOST reach (sensitivity)", "Planning verdict at n" (`task1-preregistration.md` §4 table, after E32). Task 2 P27 says `sde.csv` is derived, not a shell source; the one-CSV rule (`decisions/05`) is kept by computing the verdict from `results.csv` in the script.

**Exact edit.** Full replacement: T2.1 has a "Planning verdict at n (§4)" column and the footer lists the §4 column names; T3a.1 has "SDE, Holm (§4)" and "Planning verdict at n (§4)". The planning verdict is not a label (Appendix A, T2.1 footer).

**Cross-file effects.** OD-93 (the planning verdict is computed, not stored; Task 2 decides whether it is a column).

### S6 (D3): Q3b.1 guard states in F3b.1

**Evidence checked.** `shells.md:289` (old): "**Yes (Q3b.1):** in es, `one-per-word`'s broken-word CI is entirely below 0 (Holm) and its score CI stays above −δ on every guard benchmark. **No:** its broken-word 90% CI lies inside ±1." Task 1 P4 (E26, E27) gives the three states with the exact strings "Yes, guard passed", "Yes, quality harm shown", "Yes, quality not shown either way".

**Exact edit.** Full replacement (Appendix A, F3b.1 "Q3b.1 labels" and "Plan change"). Adoption under "not shown" is OD-52 (needs Ciro).

### S7 (D4): Q3a.4 and Q3a.5 labels in F3a.3 and T3a.3

**Evidence checked.** `shells.md:250` (old): "**Yes (a unique Spanish best):** at a cost level, one planner beats every other planner (Holm). **No (tied):** the top planners' differences lie inside ±δ." Task 1 P6 (E21) gives the per-level labels; Task 1 P15 and E23–E24 give the Q3a.5 labels in their exclusive order and the English cost level (anchor cells, OD-49).

```old (shells.md:250)
- **Yes (a unique Spanish best):** at a cost level, one planner beats every other planner (Holm). **No (tied):** the top planners' differences lie inside ±δ.
```

**Exact edit.** Full replacement (Appendix A, F3a.3 "Answers" and T3a.3 footer). "Not reached" has no label (Task 1 E20).

**Cross-file effects.** OD-48 (α, needs Ciro), OD-83 (re-selection in Q3a.5, needs Ciro).

### S8 (D5, CONFLICT-1): the exposure gate in T3a.2

**Evidence checked.** `shells.md:238` (old): "**Yes (gate passes):** Spanish exposure at k = 4 ≥ 10% [proposed threshold] (point estimate). **No (gate fails):** the CI upper bound < 10%." This already mixed the two rules. Task 1 P9 (E19): point estimate decides, no human zone ("This follows the decided wording … with a single number that the pilot cannot influence"). Task 3 P22: keeps a zone, default "E3b runs unless the upper 95% bound is below 10%". D5 (`reviews/…-spec-claude-review.md` §1): "The exposure gate's human zone gets a default." Task 1's deletion is a change to the D5 wording; Task 3 follows it.

```old (shells.md:238)
- **Yes (gate passes):** Spanish exposure at k = 4 ≥ 10% [proposed threshold] (point estimate). **No (gate fails):** the CI upper bound < 10%.
```

**Exact edit.** Full replacement (Appendix A, T3a.2 "Answers" and footer). The shell uses the point-estimate rule of `preregistration.md` Q3a.3 as its default (Task 1 is the owner of the rule text), states that the rule is OD-44, and does not write the human zone. If Ciro picks the zone default, the T3a.2 "No" reading changes to "E3b runs unless the upper CI95 bound is below 10%" and nothing else changes.

**Cross-file effects.** OD-44 (CONFLICT-1, needs Ciro); Task 1 P9 and Task 3 P22 must be reconciled in phase 2.

### S9 (Task 1 P13): Q3b.2 labels in F3b.1

**Evidence checked.** `shells.md:290` (old): "**No:** `one-per-word` vs no-adjacent-pair within ±1 (the known adjacency effect)." The phrase "the known adjacency effect" is a claim with no source (Task 3 P27: neither DUS Table 11 nor SetCommit Fig. 3 measures broken words; Task 5 P6 says the same). Task 1 P13 gives the ordered, exhaustive labels.

```old (shells.md:290)
- **Yes (Q3b.2):** `one-per-word` lies below both no-adjacent-pair and the placebo (Holm). **No:** `one-per-word` vs no-adjacent-pair within ±1 (the known adjacency effect).
```

**Exact edit.** Full replacement (Appendix A, F3b.1 "Q3b.2 labels").

### S10 (Task 1 P12, P14): Q2.4 and Q2.9 labels in F2.2 and F2.4

**Evidence checked.** `shells.md:89` (old F2.2 "Yes/No") does not give the Q2.4 label set. Task 1 P14 (E14): "AR faster", "equivalent", "dLLM faster", "unresolved", with open intervals. `shells.md:115` (old F2.4): "**No:** the interaction's 90% CI lies inside ±10%." Task 1 P12 asks each question to name θ and its Yes side. Q2.9 has one primary contrast without Holm (OD-62).

**Exact edit.** Full replacement (Appendix A, F2.2 readings; F2.4 readings).

### S11 (Task 1 P5): Q2.6 labels

**Evidence checked.** `shells.md:162` (old) gives "passes" and "overhead-bound" but not "borderline". Task 1 P5 (E15) gives the three exclusive labels on the two-sided CI95, by design.

**Exact edit.** Full replacement (Appendix A, T2.2 readings).

### S12 (Task 2 P5, P14): grammar companion in T2.1

**Evidence checked.** Task 2 P5 adds `grammar_binary_ok` (ParallelBench grammar score, p. 20 of the paper); Task 2 P14 says the denominator is `out_words`. `shells.md:58` (old) says "Grammar matches per 100 words go in a companion column group 'within-language only'". The rule set is unverified (Task 2 §6; OD-87).

**Exact edit.** Full replacement (Appendix A, T2.1 footer, companion group).

### S13 and S14 (Task 2 names and columns)

**Evidence checked.** `results-schema.md` (current `spec-final`) and Task 2 §4 list every name used. The check by script (run before this file was assembled) found every backticked name in the new shells in Task 2's §4 list, its §3 new-column table, or the existing `results-schema.md` rows. The exceptions are values, not columns: `factor`, `threshold`, `llada`, `nemotron`, `oom`, and the file `preregistration.md`.

- T0.1: `tokenizer_id`, `text_source` (values `own-output`, `flores-devtest-ref`, `reretokenized-output`), `source_row_id`, `out_words`, `retok_tokens`, `tokens_per_word`, `multi_token_words` (Task 2 P8, P3).
- T2.1: `score_primary`, `truncated`, `out_words`, `lang_fid_response_pass`, `bw_broken`, `bw_scored_words`, `grammar_binary_ok`, `grammar_matches`, `mmlu_symmetric_correct`, `mmlu_lmeval_correct` (Task 2 §4; P5).
- T2.2: `engine` (`our-loop`, `hf-generate`), `batch_size`, `wall_s`, `flops_per_word`, `peak_mem_allocated_gib`, `peak_mem_reserved_gib`, `gpu_kernel_share`, `status` (`oom`), `prompt_route`, `gpu_exclusive`, `is_warmup`, `repeat_idx`, `timing_order`, `gpu_sm_clock_mhz`, `gpu_temp_c` (Task 2 P2, P18, P20, P25).
- F2.3: `prefill_s`, `decode_s`, `engine` (Task 2 P21).
- F2.6: `flops_prefill`, `flops_step`, `flops_commit`, `bytes_prefill`, `bytes_step`, `bytes_commit`, `commit_s`, `arith_intensity` (Task 2 P6; the §3 new-column table).
- F2.7: `subwindow_nfe` (Task 2 P7), `out_tokens_content`.
- T3a.2: `tpf_content`, `tpf_raw`, `truncated`, `mgsm_extraction_failed`, `mmlu_extraction_failed`, `exp_cocommitted_words`, `exp_multipiece_words` (Task 2 P22), `exp_cross_edge_words`.
- T3b.1: `tpf_content`, `tpf_raw`, `shortfall_steps`, `steps_total`, `shortfall_positions`, `nfe_total`.
- T3b.2: the fields of `bw_detail` (Task 2 P9): `word`, `label`, `pieces`, `commit_fwd`, `same_forward`, `subtype`, `item_id`, `model_key`, `planner_grouping_rule`.

The "Commit step" of T3b.2 in the old shell is now "commit forward" (`commit_fwd`), as Task 2 defines it.

**Exact edit.** Full replacement (Appendix A, all tables).

### S15 (F2.1): single points and the Fast-dLLM v2 timing point

**Evidence checked.** `decisions/05` (F2.1 row): "Fast-dLLM v2 and Nemotron: one point each (τ = 0.9 only, `03-models.md` §2)". `decisions/03` §2 (τ = 0.9 only for those two). Task 2 P24: `V2-t0.9-sbc` has no quality run, so its tokens per word, borrowed from `V2-t0.9`, is a hypothesis. Task 3 P10 gives the sourced reason for the cache-off primary point (2509.26328 §4.3, Fig. 6a). `shells.md:71` (old) says "Fast-dLLM v2 and Nemotron: one point each (τ = 0.9)" without the timing point.

```old (shells.md:71)
- **Encodings:** color = model (Fast-dLLM v2, LLaDA, Dream, Nemotron, Qwen2.5-7B AR, Llama-3-8B AR, Nemotron AR mode); LLaDA and Dream: a line through their two speed points (k = 2, k = 4), the primary point (k = 2) marked with a larger marker; Fast-dLLM v2 and Nemotron: one point each (τ = 0.9); each AR is a single hollow point; a thin connector joins each dLLM to its AR partner.
```

**Exact edit.** Full replacement (Appendix A, F2.1 "Encodings" and "Legend"). The old line is quoted above (its text is exact).

**Cross-file effects.** OD-76 (the timing point; [proposed]).

### S16 (review §3.1): legend lines

**Evidence checked.** The review (§3.1) lists seven plot shells without a legend line: F2.3, F2.4, F2.5, F2.6, F3a.1, F3a.3, F3b.1. In `shells.md` (old) F2.7 also has none: its "Encodings" line (`shells.md:171`) and no "Legend:" line. `grep -n Legend shells.md` (old) finds legends only at lines 73, 87, 201. The list is therefore eight shells, not seven.

**Exact edit.** Full replacement (Appendix A): a "Legend:" line is added to each of the eight plot shells.

### S17 (Task 1 P20, DT2): the secondary contrast in F2.5

**Evidence checked.** Task 1 P20 (E10): "Secondary, no decision value (DT2)": es − en contrast of log(1 / content TPF), beside the primary; OD-71. `decisions/01` Q2.2 has the primary (forwards per problem). Shown as a row group, with no label.

**Exact edit.** Full replacement (Appendix A, F2.5).

### S18 (Task 2 P3, P4): the tokens-per-word and forwards-per-word rows

**Evidence checked.** Task 2 P3 (one definition, `retok_tokens` ÷ `out_words`; `text_source` per row); Task 2 P4 (forwards per word = Σ NFE ÷ Σ words; pooled). The old `shells.md:19` gives the Qwen2.5-7B outputs row with free text in its "Text source" column.

**Exact edit.** Full replacement (Appendix A, T0.1 and F2.5 rows). The basis question (canonical or generated tokens) is OD-89 (needs Ciro); the shell follows Task 2's canonical default.

### S19 (Task 1 P18): Q2.3 (i) and (ii) columns in T2.2

**Evidence checked.** `shells.md:144` (old) "Q2.3 decision (es-en of log time ratio) [proposed addition]". Task 1 P18 makes part (i) a decision with its own family (OD-68, needs Ciro). OD-35 (proposed) makes the es−en interaction the primary. Both are in the decided question (`decisions/01` Q2.3).

```old (shells.md:144, header)
| Model (cell) | Path | Lang | B | s per item p50 | s per item p95 | words/s | tokens/s | FLOPs per word | Peak memory allocated (GiB) | Peak memory reserved (GiB) | GPU-kernel share [CI] | Q2.6 label | OOM batch | Q2.3 decision (es-en of log time ratio) [proposed addition] |
```

**Exact edit.** Full replacement (Appendix A, T2.2 header). Column (i) shows "[OD-68 pending]" until Ciro decides (CONFLICT-2).

### S20 (Task 1 P21, E13): DT3 and the Q2.4 definition

**Evidence checked.** Task 1's summary (P21) keeps the decided numerator. Its outcome text (E13) says "words/s = Σ output words before each item's first end-of-text token ÷ batch wall time". The two cannot both be the primary (CONFLICT-3). Task 1's table gives "no" for Ciro's involvement; its OD table gives "yes" for OD-78. The shell does not restate the definition: it points to `preregistration.md` Q2.4, with the decided numerator, and shows the pre-EOS version as a sensitivity only (OD-37).

**Exact edit.** Full replacement (Appendix A, F2.2 "y (main panel row)" and footer). Flagged; needs Ciro (OD-37) and a fix of Task 1's E13 text before phase 2.

### S21 (Task 1 P19, P22): DT1 and DT4 in the T2.2 footer

**Evidence checked.** Task 1 P19 (DT1 expectation); P22 (DT4: interleaved order, clocks, temperature, power state, run index, order seed). Task 2 has `timing_order`, `gpu_sm_clock_mhz`, `gpu_temp_c` (P18). Task 2 does not define `run_index`, `order_seed`, `mem_clock_mhz`, `power_state` (OD-93).

**Exact edit.** Full replacement (Appendix A, T2.2 footer).

### S22 (Task 1 P23, P24): DT5 and DT6 flags in the T2.1 footer

**Evidence checked.** Task 1 P23 (E36): truncation-imbalance flag at 5 pp, printed beside the primary; P24 (E37): MMLU-ProX extraction asymmetry flag at 5 pp, symmetric regex beside the lm-eval primary. Both are "needs Ciro: yes" in Task 1 (the flags are an addition to the decided analysis).

**Exact edit.** Full replacement (Appendix A, T2.1 footer). OD-73.

### S23 (Task 2 P16): kernel share numerator

**Evidence checked.** `spec.md:367` (Q2.6 "How", decided wording: "sum kernel durations from the exported Chrome trace"). Kernels on several streams can overlap; then the sum exceeds the wall time (Task 2 P16). The shell follows the decided wording, with the overlap as a check.

**Exact edit.** Full replacement (Appendix A, T2.2 footer). OD-88 (needs Ciro).

### S24 (DT rename): design threats in the shells

**Evidence checked.** The old shells have no bare T1–T7 (`grep`), so the rename adds DT names where a shell cites a threat (T2.1, T2.2, F2.5, T3a.2 footers). **Exact edit.** Full replacement.

### S25 (F2.7): the optional curve

**Evidence checked.** `shells.md:175` (old): "A large estimated waste could motivate the HF continuous-batching AR curve as an engine ceiling [decided as optional]." The curve is Task 3's OD-74 (its text is proposed; not costed). Task 3 §5 and `decisions/01` Q2.5 ("could be added") support "proposed".

**Exact edit.** Full replacement (Appendix A, F2.7 "Plan change"). OD-80.

### S26 (review §3.1): the "A1…" clash, rejected as applied

**Evidence checked.** The review's "The 'A1…' labels are used twice" concerns the cost labels A1–A8 in `spec.md` §12.1 (Task 3 P13 renames them CM1–CM8) and `open-decisions.md` §5 (A1–A9). In the old `open-decisions.md`, the A-labels (A1–A9) are defined once, in §5. Task 3 P5 asks that the A8 text read "≈ 80 hours", which is Appendix B §5. **Verdict: reject as applied to this file**: no duplicate remains once Task 3's rename is applied.

### O1 (D1–D6): §0 of `open-decisions.md`

**Evidence checked.** The review's §1 (D1–D6) with Ciro's decisions; `decisions/01` line 88 and `decisions/03` line 21 (D1 corrected); `decisions/01` line 91 ("LLaDA is [agent's call] … 73 of 84 PDFs"; erratum applied). The old file's §1 said "No `CONFLICT-n` item" with near-conflicts only; D1 was not in it. **Exact edit.** Full replacement (Appendix B §0). The old text quoted for the closed OD-29 and OD-61 rows (to be replaced):

```old (open-decisions.md, OD-61 row)
| OD-61 | Holm also applied to TOST (equivalence) p-values | [proposed: spec-writer] | as stated | `preregistration.md` §2.2 |
```

### O2 (D1, CONFLICT-1 to 4): §1 conflicts

**Evidence checked.** `decisions/01` line 88 and `decisions/03` line 21 (the corrected lines); the other conflicts are in §0 of this file. **Exact edit.** Full replacement (Appendix B §1). CONFLICT-1 to 4 are in Appendix B; each names the proposals and the rows.

### O3 (Task 1 P8, P11; Task 2 P17; Task 3 P22): §2 blockers

**Evidence checked.** Task 1 P7 (freeze before pilot; the file's approval line is the gate for the GPU job); P8 (the pilot-settable values, with the E3a-2 grid and priority order approved before the pilot); P11 (hold-out default fixed at approval; X14 only before the pilot). Task 2 P17 (seeded list and hash). Task 3 P22 (freeze SHA; D5). **Exact edit.** Full replacement (Appendix B §2): rows OD-69, OD-70 and the freeze row are added.

### O4 (new items): §3.1 and the other sections

**Evidence checked.** Each new item is in the proposal named in §1.1 with its file and line; they are inserted by importance within each section (§3.1 "items that change what a result can decide"; §3.2 naming; §3.3 models and protocol; §3.4 process). **Exact edit.** Full replacement (Appendix B §3).

### O5 (amended items): OD-44, OD-52, OD-33, OD-48, OD-49, OD-37, OD-34, OD-15, OD-35, OD-10, OD-11, OD-53, OD-40, OD-28

**Evidence checked.** The old file's rows (quoted in the full text of the old file; `open-decisions.md` lines 43 (OD-29), 44 (OD-10), 45 (OD-11), 46 (OD-33), 47 (OD-44) and 52 (OD-61)). Task 1 and Task 3 give the new texts (§1.1 above). **Exact edit.** Full replacement (Appendix B §3.1). OD-10 and OD-11 are kept; their text changes are in Appendix B.

```old (open-decisions.md, OD-44 row)
| OD-44 | **Exposure threshold for E3b** (Q3a.3): 10%; runs if point estimate ≥ 10%, not if upper CI < 10%, else human | [proposed] (`decisions/01` §6) | as stated | Q3a.3 |
```

### O6 (planner naming): §3.2

**Evidence checked.** `vault/40-decisions/ADR-0001-planner-naming.md:36` (the table: `top-k` — "LLaDA: k = L/N fijo"); `src/dllm_planners/decoding/planners/count.py:16` (`TopK`, a fixed k per step, ties to the lowest index); `count.py:58` and `:164` (`top-k-schedule` and `top-k-schedule-dream`: they take `steps` and `n_masked`, a block schedule). `count.py` docstring: `TopK` and `top-k-schedule` "can differ on ties". `analysis/paired.py:17` refers to a `top-k-schedule*` reference with steps == max_new_tokens. Task 2 P20: AR rows are `top-k` with k = 1 (AGENTS.md); unmapped published planners get `published-only`; `planner_ordering_score` is the third axis. Task 3 P34 and Task 5 X14 (PARD and DUS family mapping, unverified; AGENTS.md: "DUS holds; PARD does not" (review §3.5; AGENTS.md requires the check)). **Exact edit.** Full replacement (Appendix B §3.2). Needs Ciro, and an ADR only if a human agrees (AGENTS.md).

### O7 (decisions/03 unlabelled items): §3.3

**Evidence checked.** `decisions/03-models.md` §1 (E3 tiers: Dream and Nemotron tier 2; LLaDA "E3a-2 if budget allows"; "Excluded" list at line 36); §2 (the v1 cache port: "Porting the v1 cache is out of scope", line 68); §4 (the optional block-32 point, line 128, approved "without excluding it; kept optional"). The review §3.1 lists these as unlabelled. **Exact edit.** Full replacement (Appendix B §3.3 and §3.4), each as [proposed: `decisions/03`, unlabelled] with OD-46, OD-77, OD-78, OD-79 and OD-80 as the IDs.

### O8 (OD-76, OD-85, OD-90): §3.3

**Evidence checked.** OD-76: Task 3 P10 and Task 2 P24. OD-85: Task 3 P2 and P18 (4.2 h, 9.0 h, 18.7 h at B ≤ 4, 8, 16, linear rule). OD-90: `paper-numbers-check.md` row 33 (Task 5 P19: measured 1.771 es and 1.073 en vs `decisions/04` §2 1.92 and 1.26). **Exact edit.** Full replacement (Appendix B §3.3).

### O9 (OD-86, OD-87, OD-91, OD-92, OD-93): §3.4

**Evidence checked.** OD-86: Task 3 P36 (`bench plan` charges threshold cells one forward per token; ≈ 2.5 × the TPF model). OD-87: Task 2 §6. OD-91: Task 5 P23 (isolation incomplete; two attempts; deviation log Part 1). OD-92: Task 5 X16 (`datasets/README.md` says the author is Claude Code). OD-93: Task 1 cross-file list (`run_index`, `order_seed`, `sm_clock_mhz`, `mem_clock_mhz`, `gpu_temp_c`, `power_state`, `engine`, `guard_state`, `regret_label`, `level_label`, `top_ahead`, `words_pre_eos`) against Task 2 §4. **Exact edit.** Full replacement (Appendix B §3.4).

### O10 (budget numbers): §4

**Evidence checked.** Task 3 §3 (cost model) and P18 (Q2.3 80.0 h; X10 saves 37.0 h, 43.0 h remain; Q2.4 26.6 h; tier-1 base 721.4 h; range 729–774 h). Task 3 §5 asks for "≈ 37 h saving; 43 h remaining" for X10, "A8 about 80 h", "OD-1 729–774 h". `open-decisions.md` (old) §4: X10 "≈ 50". `open-decisions.md` (old) OD-1: "about 710–760". The old text of the two rows:

```old (open-decisions.md, X10 row)
| X10 | Q2.3 timing on 100-item subsamples instead of all MGSM and FLORES items | ≈ 50 | no (proposed) | Q2.3 **cannot decide** (SDE 11-23% > 10%); F2.1 and T2.2 still drawn. |
```

```old (open-decisions.md, A8 row)
| A8 | Q2.3 on every speed point of every pair | Deciding Q2.3 needs full-n timing (FLORES all sentences); that is ≈ 75 hours | Cut X10 or X11 |
```

**Exact edit.** Full replacement (Appendix B §4). D1's cost (the Dream sweep: 4.2 h in the base) and the items outside the base (F2.3 +19 h; calibration −16 h) are stated. X19 includes the sweep. X14 is marked "before the pilot only".

### O11 (A6, A8, A9): §5

**Evidence checked.** Task 3 §5 (A8 ≈ 80 h); Task 3 P2 (the Dream sweep); the old A9 text. **Exact edit.** Full replacement (Appendix B §5).

### O12 (limits): §6

**Evidence checked.** Task 3 §7 (not checked); Task 5 §7 (the Nemotron and LLaDA table status). **Exact edit.** Full replacement (Appendix B §6).

## 4. Names and IDs other tasks must use

- **Shell IDs:** unchanged (T0.1, T2.1, T2.2, T3a.1, T3a.2, T3a.3, T3b.1, T3b.2; F2.1–F2.7, F3a.1–F3a.3, F3b.1). New: none.
- **Labels (as in `preregistration.md` §2.2 and the question sets):** Yes; No; No (effect below δ); No (Holm-TOST sensitivity) (a note beside No); Reverse; Inconclusive; AR faster; equivalent; dLLM faster; unresolved; passes; borderline; overhead-bound; unique best; tied within δ; top ahead; inconclusive; not reached; carries over; does not carry over; No (adjacency); No (any boundary-like constraint); Yes (word identity matters beyond adjacency); Yes, guard passed; Yes, quality harm shown; Yes, quality not shown either way.
- **Planning verdict strings:** can decide; depends; cannot decide at this n (Task 1 §4 table).
- **Columns used in the shells:** the `results-schema.md` names (Task 2 §4 and the existing rows). Task 1 asked for `guard_state`, `regret_label`, `level_label`, `top_ahead`, `words_pre_eos`, `run_index`, `order_seed`, `mem_clock_mhz`, `power_state`: these are not Task 2 columns; the shells derive the labels and use `timing_order` for the order (OD-93).
- **Design threats:** DT1–DT7 (§1.3).
- **OD numbers:** §1.1.

## 5. Could not check

- **CONFLICT-3** rests on reading two sentences of Task 1 (P21 and E13); its author was not asked.
- **Costs other than those Task 3 recomputed.** Only the rows Task 3 recomputed are final (base, Q2.3, Q2.4, E3a-2 calibration, Dream sweep, F2.3, V2 and per-model sensitivities). X1, X3–X5, X7, X9, X11, X13 and X15–X18 keep the one-shot figures and are marked "not recomputed".
- **Whether the shells' Yes/No readings are the full rules.** They summarize `preregistration.md` §2.2 and the question's own rule; the rules are Task 1's to fix.
- **The grammar rule set** (`grammar_binary_ok`): not checked (OD-87).
- **The planning verdicts** depend on the SD assumptions (`preregistration.md` §4), not on data.
- **The Q3a.4 α and the Q3a.5 re-selection** are statistical choices; the sims in Task 1 §3 are on an assumed model.
- **The file sizes after phase 2** (about 39 KB for `shells.md`; about 51 KB for `open-decisions.md`): not checked against any repo limit.
- **No human has reviewed** any part of this file or of the two proposals it depends on.

---

## Appendix A. `spec-final/shells.md`: full new text (phase 2 replaces the file with this text)

Old file: `spec-final/shells.md`, sha256 `1ce62b4bade18b35762c04f6d1a5212996f83b9b353d046247fa2b1ae45f827f`. The block below is the new file, without its outer fence.

````markdown
# Table and plot shells (issue #14)

> - **Status:** empty shells drawn before any run, for every item in `decisions/05-plots-and-tables.md` [decided: Ciro, 2026-11-02]. Revised in phase 2 of the 2026-11-02 review (D1, D2, D3, D4 and the results-schema names). No human has reviewed this file.
> - **Source of every number:** the one results CSV (`results-schema.md`). Column names in backticks are `results-schema.md` names; "derived" quantities are computed by the script from that CSV, with the definitions in `results-schema.md` ("Derived, not stored"). Planning verdicts ("can decide", "depends", "cannot decide at this n") are computed by the script from the CSV with the rule of `preregistration.md` §4; they are not a separate source [decided: one CSV, D2].
> - **Common conventions** [proposed: spec-writer, OD-59]: es is drawn in one fixed color and en in another throughout; dLLMs as filled markers and AR as hollow markers. Displayed intervals are percentile intervals, **unadjusted**: CI95 for display and CI90 for the containment test of "No". Holm-adjusted p-values decide "Yes" and "Reverse" (`preregistration.md` §2.2). Every figure footer names the GPU (L4), dtype (bf16), batch size, decoding (greedy, or "Dream sampled T 0.1, top-p 0.9, top-k 50; 2 seeds"), the commit SHA and the CSV it was built from.
> - **Decision labels** are those of `preregistration.md` §2.2, with the question-specific sets quoted in each shell: "Yes", "No", "No (effect below δ)", "Reverse", "Inconclusive" for contrasts; "AR faster", "equivalent", "dLLM faster", "unresolved" (Q2.4); "passes", "borderline", "overhead-bound" (Q2.6); "unique best", "tied within δ", "top ahead", "inconclusive", "not reached" (Q3a.4); "carries over", "does not carry over", "inconclusive" (Q3a.5); the Q3b.1 and Q3b.2 sets. The planning verdict is a separate column or footer entry and never changes a label [D2].
> - **Additions:** no new item. Every question in `decisions/01` has a shell, except Q3b.4 (backlog, no runs) and Q2.7 (a scope decision; its descriptive AR-path check is a row group of T2.2). Where a decided table lacked a column for its question's decision label, I added one, marked [proposed addition] (OD-59). Every plot shell has a legend line (the eight that lacked one are F2.3, F2.4, F2.5, F2.6, F2.7, F3a.1, F3a.3 and F3b.1).
> - Each shell states: the question it answers, the reading that means **yes**, the reading that means **no**, and **what changes in the plan**.

---

## E0

### T0.1. Tokens per word and share of multi-token words, by tokenizer and language (FLORES+ devtest references and AR outputs)

| `tokenizer_id` (models using it) | `text_source` | `lang` | Words (n) (sum of `out_words`) | `tokens_per_word` [CI95] (`retok_tokens` ÷ `out_words`) | % words with ≥ 2 tokens [CI95] (`multi_token_words` ÷ `out_words`) | es / en ratio of `tokens_per_word` | Within-pair fertility difference flag |
|---|---|---|---|---|---|---|---|
| `qwen2.5` (Fast-dLLM v2 7B, Dream-v0-Instruct-7B, Qwen2.5-7B-Instruct) | `flores-devtest-ref` | es | | | | | |
| `qwen2.5` | `flores-devtest-ref` | en | | | | | |
| `qwen2.5` | `own-output` (Qwen2.5-7B outputs: MGSM / MMLU-ProX / IFEval / FLORES) | es | | | | | |
| `qwen2.5` | `own-output` (same) | en | | | | | |
| `llada` (LLaDA-8B-Instruct) | `flores-devtest-ref` | es | | | | | |
| `llada` | `flores-devtest-ref` | en | | | | | |
| `llama-3` (Llama-3-8B-Instruct) | `flores-devtest-ref` | es | | | | | |
| `llama-3` | `flores-devtest-ref` | en | | | | | |
| `llama-3` | `own-output` (Llama-3 outputs, per benchmark) | es | | | | | |
| `llama-3` | `own-output` (same) | en | | | | | |
| `llada` | `reretokenized-output` (Llama-3 outputs re-tokenized under `llada`; `source_row_id`) | es | | | | | |
| `llada` | `reretokenized-output` (same) | en | | | | | |
| `nemotron` (Nemotron-Labs-Diffusion-8B, if gated in) | `flores-devtest-ref`; Nemotron AR-mode outputs (`own-output`) | es / en | | | | | |

Footer: word = a `\p{L}+` run (OD-24); one definition of tokens per word, the canonical re-tokenized count (`retok_tokens`), for every row [proposed, Task 2 P3; the basis question is OD-89]; E0 rows are keyed by `tokenizer_id`.

- **Answers:** Q0.1 (descriptive).
- **Yes / no reading:** not a yes/no question. The pair flag reads "flagged" when the tokens per word of the two models of a pair differ by more than 10% in either language [threshold proposed, OD-32], otherwise "ok".
- **Plan change:** a flagged pair has its per-token comparisons (TPF, FLOPs per token, tokens/s) marked and its per-word comparisons primary. Expected to flag LLaDA vs Llama-3 [hypothesis].
- Style source: Fayyaz 2610.25835 Table D.1.

---

## E2: dLLM vs AR, quality, speed and cost, es vs en

### T2.1. dLLM vs AR quality at the dLLM's primary point, by pair, benchmark and language

| Pair | Benchmark | Lang | `score_primary` dLLM [CI95] | AR score [CI95] | Δ = dLLM − AR [CI95] | es − en contrast of Δ [CI95] | Decision label (§2.2) | Planning verdict at n (§4) | Truncation % (`truncated`; dLLM / AR) | Words per item (`out_words`; dLLM / AR) | Language fidelity, response pass % (`lang_fid_response_pass`; dLLM / AR) | Broken words per 100 words (`bw_broken` ÷ `bw_scored_words`; dLLM / AR) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fast-dLLM v2 τ 0.9 / Qwen2.5-7B | MMLU-ProX | es | | | | (one value per pair × benchmark, on the es row) | | | | | | |
| | MMLU-ProX | en | | | | | | | | | | |
| | FLORES (chrF++) | es (en→es) | | | | | | | | | | |
| | FLORES (chrF++) | en (es→en) | | | | | | | | | | |
| | MGSM (descriptive) | es / en | | | | | — | | | | | |
| | IFEval (descriptive) | es / en | | | | | — | | | | | |
| LLaDA-8B k = 2 / Llama-3-8B | MMLU-ProX | es / en | | | | | | | | | | |
| | FLORES | es / en | | | | | | | | | | |
| | MGSM (descriptive) | es / en | | | | | — | | | | | |
| Dream-7B k = 2 (2 seeds) / Qwen2.5-7B | MMLU-ProX | es / en | | | | | | | | | | |
| | FLORES | es / en | | | | | | | | | | |
| | MGSM (descriptive) | es / en | | | | | — | | | | | |
| Nemotron diffusion τ 0.9 / Nemotron AR mode (Q2.8, if gated in) | MMLU-ProX, FLORES, MGSM, IFEval | es / en | | | | | | | | | | |

Footer:
- Holm family per question (Q2.1 m = 6; Q2.8 m = 2); δ (5 pp MMLU-ProX, MGSM, IFEval; 2 chrF++ FLORES); the Holm-TOST sensitivity is printed beside every "No" as "No (Holm-TOST sensitivity)" with its Holm-adjusted p-value; a disagreement with the primary label is stated in the text.
- Planning verdict from the `preregistration.md` §4 table: "SDE, Holm", "'No' reach, unadjusted CI90 (primary)" and "Planning verdict at n" for the row's question × benchmark.
- The Q2.1 floor-gate result per model × benchmark (OD-33).
- Flags: DT5 (truncation imbalance, `truncated`, flagged at 5 pp); DT6 (MMLU-ProX extraction asymmetry, `mmlu_symmetric_correct` beside `mmlu_lmeval_correct`, flagged at 5 pp). Flags change no label.
- Companion column group "within-language only": `grammar_binary_ok` share (ParallelBench grammar, secondary; OD-87) and `grammar_matches` per 100 `out_words`.

- **Answers:** Q2.1; Q2.8 (Nemotron rows).
- **Yes:** the es − en contrast of Δ has a Holm-adjusted p < 0.05 with the estimate below 0 on MMLU-ProX or FLORES: the dLLM loses more against its AR in Spanish.
- **No:** the 90% CI (unadjusted) of the contrast lies inside ±5 pp (MMLU-ProX) or ±2 chrF++ (FLORES). The labels follow the precedence table of `preregistration.md` §2.2, with "No (effect below δ)" when a detectable effect lies inside ±δ.
- **Plan change:** "Yes" keeps E3's Spanish motivation and points Q3a.1 at it; "No" leaves E3's Spanish motivation to Q3a.1/Q3a.2; a model below the floor gate on a benchmark does not enter E3 for it. For Q2.8, "Yes" means the paradigm alone costs more in Spanish.
- Style source: reviewer E0/E2.

### F2.1. Quality vs speed at batch 1 on the L4

- **Title:** "Quality vs seconds per item at batch 1 (L4, bf16): dLLMs at their speed points and their AR partners, Spanish vs English"
- **x:** `wall_s` per item, p50, log scale (s). Horizontal error bar: p25–p75 [proposed].
- **y:** `score_primary` in its own unit (accuracy % for MGSM, MMLU-ProX, IFEval; chrF++ for FLORES), with CI95 (unadjusted).
- **Encodings:** color = model (Fast-dLLM v2, LLaDA, Dream, Nemotron, Qwen2.5-7B AR, Llama-3-8B AR, Nemotron AR mode); LLaDA and Dream: a line through their two speed points (k = 2, k = 4), the primary point (k = 2) marked with a larger marker. **Fast-dLLM v2 and Nemotron: one point each, at τ = 0.9 only** (the only threshold point in E2, `decisions/03` §2). For Fast-dLLM v2 that point is the primary timing point `V2-t0.9`, sub-block cache off (OD-76); its quality cell is `V2-t0.9`. The cache-on point `V2-t0.9-sbc` has no quality run, so it is not plotted here; it appears in F2.2 and T2.2 only. Each AR is a single hollow point; a thin connector joins each dLLM to its AR partner.
- **Panels:** rows = benchmark (MMLU-ProX, FLORES, MGSM, IFEval), columns = language (es, en).
- **Legend:** model and point type; notes "no k = 1 point in E2" and "Fast-dLLM v2 and Nemotron: single τ = 0.9 point".
- **Answers:** Q2.1 (y-axis gaps) and Q2.3 (x-axis gaps).
- **Yes reading:** in the es panels the dLLM-AR vertical gap (Q2.1) or the dLLM's x-advantage (Q2.3) is worse than in the en panels, beyond δ. **No reading:** the gaps in es and en panels are the same within δ. The decision itself comes from T2.1 and T2.2 labels.
- **Plan change:** as T2.1 and T2.2.
- Style sources: LLaDA 2502.09992 Fig. 5; Lafa 2610.28559 Fig. 8; TiDAR 2511.08923 Fig. 4.

### F2.2. Throughput vs batch size on the L4 (all three dLLM–AR pairs)

- **Title:** "Output words per second vs batch size (L4, bf16, static batches, forced output length): dLLM vs AR, Spanish vs English"
- **x:** batch size B (`batch_size`), log₂ scale, from 1 to each model's OOM batch (`status` = `oom` marks it).
- **y (main panel row):** words/s (derived), the Q2.4 quantity defined in `preregistration.md` Q2.4 (decided numerator; the pre-EOS sensitivity is printed beside it, OD-37), mean over the 10 measured batches with CI95.
- **y (secondary panel row):** tokens/s (derived).
- **Encodings:** color = model; line style = language (solid es, dashed en); Fast-dLLM v2 drawn twice: sub-block cache on and off (`sub_block_cache`, marker shape); the OOM batch of each model marked with an "×" at the axis edge; the crossover band shaded between the last B labelled "dLLM faster" and the first B labelled "AR faster" (labels per `preregistration.md` Q2.4). Dream (k = 2, primary point `DR-k2`) is drawn as a full-canvas sweep (D1).
- **Panels:** columns = pair: Fast-dLLM v2 vs Qwen2.5-7B; LLaDA vs Llama-3-8B; **Dream vs Qwen2.5-7B (Dream route, D1)**; rows = words/s, tokens/s; a second figure for the FLORES prompt bucket if run.
- **Legend:** model, cache on/off, language, crossover band, OOM marker.
- **Footer:** DT3 (share of forced tokens past each item's first EOS, per cell, derived; OD-37); the Q2.4 labels per cell; `batch_nfe` for the full-canvas batches.
- **Answers:** Q2.4, for the three pairs.
- **Yes reading** (the AR overtakes): "AR faster" at some B below the OOM batch; its position per language is the answer. **No reading:** "dLLM faster" (or "equivalent") up to the model's OOM batch in both languages. "Unresolved" is printed as itself and is not read as either.
- **Plan change:** a crossover at B ≤ 2 → the dLLM advantage is single-user only on the L4; no crossover before a model's OOM batch → the OOM batch is reported and an 80 GB GPU is needed to see the crossover (human request). This applies to LLaDA, Dream and Fast-dLLM v2. Dream's sweep, like LLaDA's, has no separate prefill and its time is set by the canvas (DT1).
- Style sources: Kim 2510.04146 Fig. 4; Peng 2510.18480 Fig. 2; Fast-dLLM v2 Fig. 5.

### F2.3. Latency vs output length at batch 1

- **Title:** "Latency vs forced output length at batch 1 (L4): prefill and decode for AR and block models, total for full-canvas models"
- **x:** forced output length (tokens), with a secondary top axis in output words using each model's tokens per word in that language (`tokens_per_word`).
- **y:** seconds per item (`wall_s`); a second panel row in seconds per output word.
- **Encodings:** stacked bars or stacked areas: prefill (light, `prefill_s`) and decode (dark, `decode_s`) for AR and block models; a single total bar (`wall_s`) for LLaDA and Dream labelled "no separate prefill (not applicable)"; color = model; hatch = language. AR prefill and decode come from the loop rows (`engine` = `our-loop`); the HF rows give totals only [Task 2 P21].
- **Legend:** prefill (light) and decode (dark); total bar for full-canvas models; color = model; hatch = language.
- **Panels:** columns = pair; rows = per item, per word.
- **Answers:** Q2.3 (where the time goes).
- **Yes / no reading:** descriptive support for Q2.3: it shows whether a Spanish speed gap comes from prefill (longer prompts), from decode, or from length.
- **Plan change:** none by itself; it explains T2.2.
- **Forced lengths** [proposed: spec-writer, OD-23]: 128, 256, 512 tokens on MGSM-0 prompts. The timing cost is not in the 721 h base; if accepted it adds about 19 h at 100 items per language (OD-84).
- Style source: Kim Fig. 1 and Fig. 3.

### F2.4. Short vs long prompt interaction

- **Title:** "dLLM / AR wall-clock ratio per MGSM problem, 0-shot vs 8-shot native CoT, Spanish vs English (L4, batch 1)"
- **x:** prompt condition: 0-shot, 8-shot (categorical).
- **y (top row):** geometric mean of `wall_s` (dLLM) ÷ `wall_s` (AR) per problem (log scale, ratio), CI95.
- **y (bottom row):** MGSM accuracy (%) per model, CI95.
- **Encodings:** one line per language (es solid, en dashed) connecting 0-shot to 8-shot; the Q2.9 interaction value with CI95 printed in each panel.
- **Legend:** language (es, en); the interaction value with its CI, per panel.
- **Panels:** columns = pair (LLaDA / Llama-3 [primary]; Dream / Qwen2.5-7B; Fast-dLLM v2 / Qwen2.5-7B).
- **Answers:** Q2.9 (one primary contrast, m = 1; OD-62).
- **Yes:** in the LLaDA panel the es line rises more steeply than the en line: the interaction has a p < 0.05 (single contrast, no Holm) and its CI95 lies above 0. **No:** the interaction's CI90 lies inside ±10%.
- **Plan change:** "Yes" → long Spanish prompts favor the AR more; E3a-2's seconds axis states the prompt length; "No" → prompt length and language do not interact for this pair.
- Style source: new (Peng §5.1 and Kim Fig. 1 vary prompt length in English only, per `decisions/05`).

### F2.5. Language cost decomposition (forest plot)

- **Title:** "Spanish / English ratios of cost components per dLLM, MGSM (same problems), with 95% CIs"
- **y (rows):** per dLLM (Fast-dLLM v2 τ 0.9, Nemotron τ 0.9, LLaDA k = 2, LLaDA k = 4, Dream k = 2, Dream k = 4), the components: `out_words` per item; `tokens_per_word`; forwards per content token (`nfe_total` ÷ `out_tokens_content`); forwards per item (`nfe_total`); forwards per word (cell; `nfe_total` summed ÷ `out_words` summed).
- **Secondary row group (DT2, no label):** es − en contrast of log(1 / content TPF) (`tpf_content`), shown beside the primary with its CI95; it explains whether the forwards difference comes from words, tokens or forwards per token [proposed, OD-71].
- **x:** es / en ratio, log scale, with a vertical line at 1 and a shaded band from 1/1.1 to 1.1 (δ = 10%).
- **Encodings:** point + CI95; threshold models (decision rows of Q2.2) in solid markers; LLaDA and Dream (descriptive; forwards per item fixed by construction) in hollow markers.
- **Legend:** solid = threshold models (decision rows); hollow = full-canvas models (descriptive); band = δ.
- **Answers:** Q2.2 (primary: forwards per problem, `decisions/01` Q2.2).
- **Yes:** for Fast-dLLM v2 (and Nemotron), the forwards-per-item es/en ratio is above 1 with a Holm-adjusted p < 0.05. **No:** its CI90 lies inside the 1/1.1–1.1 band.
- **Plan change:** "Yes" confirms the double multilingual tax with English measured; the E3a-2 cost axis stays per word as decided. The DT2 row is read beside the primary, never in place of it.
- Style source: Fayyaz Fig. D.1.

### F2.6. Roofline on the L4

- **Title:** "Roofline on the NVIDIA L4: achieved FLOP/s vs arithmetic intensity per model and phase (batch 1 and largest batch)"
- **x:** arithmetic intensity (`arith_intensity`, FLOP/byte), log scale.
- **y:** achieved FLOP/s per phase (derived): (`flops_prefill` + `flops_step` + `flops_commit`) ÷ the phase time (`prefill_s`, `decode_s`, `commit_s`, CUDA events; our loop only for `commit_s`), log scale. Per-phase bytes (`bytes_prefill`, `bytes_step`, `bytes_commit`) feed the x-value of each phase.
- **Encodings:** the memory roof (slope = 300 GB/s) and the compute roof (121 TFLOP/s dense bf16), ridge near 403 FLOP/B [hypothesis: spec-sheet values as reported by agent, unverified]; points per model × phase: AR prefill, AR decode, Fast-dLLM v2 block forward, LLaDA canvas forward, Dream canvas forward at B = 1 and at its largest batch (D1); marker size = batch size; color = model.
- **Panels:** none (one panel); a second panel for the largest batch if crowded.
- **Legend:** model, phase, marker size = batch size; roofs. Loop walls are trace-mode only (per-forward synchronization) [Task 2 P6].
- **Answers:** the "full story" of E2 (kept by Ciro); no decision rule.
- **Yes / no reading:** descriptive: which phases are memory-bound and which compute-bound on the L4.
- **Plan change:** none; it explains F2.2.
- Style sources: Kim Fig. 2; Peng §5.2.

### T2.2. Cost at batch 1 and at the largest batch

| Model (cell) | `engine` | Lang | `batch_size` (B) | `wall_s` p50 (s per item) | `wall_s` p95 | words/s (derived) | tokens/s (derived) | `flops_per_word` | `peak_mem_allocated_gib` | `peak_mem_reserved_gib` | `gpu_kernel_share` [CI95] | Q2.6 label | OOM batch (`status` = `oom`) | Q2.3 (i) per-language label [OD-68] | Q2.3 (ii) es−en label (primary, OD-35) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fast-dLLM v2 τ 0.9 (`V2-t0.9`) | `our-loop` | es | 1 | | | | | | | | | | | | |
| Fast-dLLM v2 τ 0.9 (`V2-t0.9`) | `our-loop` | en | 1 | | | | | | | | | | | | — |
| Fast-dLLM v2 τ 0.9, cache off / on (`V2-t0.9`, `V2-t0.9-sbc`) | `our-loop` | es / en | max | | | | | | | | | | | — | — |
| LLaDA k = 2 (`LL-k2`) | `our-loop` | es / en | 1 | | | | | | | | | | | | |
| LLaDA k = 4 (`LL-k4`) | `our-loop` | es / en | 1 | | | | | | | | | | | | — |
| LLaDA k = 2 (`LL-k2`) | `our-loop` | es / en | max | | | | | | | | | | | — | — |
| Dream k = 2 (`DR-k2`) | `our-loop` | es / en | 1 | | | | | | | | | | | | |
| Dream k = 2 (`DR-k2`), batch sweep (D1) | `our-loop` | es / en | max | | | | | | | | | | | — | — |
| Dream k = 4 (`DR-k4`) | `our-loop` | es / en | 1 | | | | | | | | | | | | — |
| Nemotron τ 0.9 / AR mode (if gated in) | `our-loop` / `hf-generate` | es / en | 1, max | | | | | | | | | | | | |
| Qwen2.5-7B AR, `prompt_route` = Fast-dLLM v2 | `hf-generate` | es / en | 1, max | | | | | | | | | | | — | — |
| Qwen2.5-7B AR, `prompt_route` = Dream (D1) | `hf-generate` | es / en | 1, max | | | | | | | | | | | — | — |
| Qwen2.5-7B AR (Q2.7 check) | `our-loop` | es / en | 1 | | | | | | | | | | | — | — |
| Llama-3-8B AR | `hf-generate` | es / en | 1, max | | | | | | | | | | | — | — |
| Llama-3-8B AR (Q2.7 check) | `our-loop` | es / en | 1 | | | | | | | | | | | — | — |

Footer: benchmark (MGSM-0 and FLORES, separate blocks); GPU exclusivity (`gpu_exclusive`); warmup and measured counts (`is_warmup`, `repeat_idx`: 5 warmup and 10 measured runs); timing order (`timing_order`: randomized or interleaved, DT4) and clocks and temperature (`gpu_sm_clock_mhz`, `gpu_temp_c`); the Q2.7 ratio t_loop / t_HF per AR model. The OOM batch of Dream is unknown until it runs (OD-85). The `gpu_kernel_share` numerator (sum or union of kernel time) is OD-88.

DT1 (full-canvas cells, LLaDA and Dream): the Q2.3 time is set by the cap and k; the expectation is preregistered and an adjusted value is printed beside G (`preregistration.md` §2.3).

- **Answers:** Q2.3 (column (i) at B = 1: per-language; column (ii): es−en interaction), Q2.4 (B = max, OOM batch), Q2.6 (kernel share); Q2.7 (descriptive rows).
- **Q2.3 (ii), yes:** the es − en difference of log(t_dLLM / t_AR) has a Holm-adjusted p < 0.05 with the estimate above 0: the dLLM's batch-1 speedup is smaller in Spanish. **No:** its CI90 lies inside ±10% (unadjusted).
- **Q2.3 (i), yes:** per language, mean log(t_dLLM / t_AR) below 0 with a Holm-adjusted p < 0.05 (the dLLM is faster in that language). Own family, m = 12 (16 with Nemotron). The column shows "[OD-68 pending]" until Ciro decides the rule.
- **Q2.6:** "passes" if the CI95 lower bound of `gpu_kernel_share` ≥ 70%; "overhead-bound" if the CI95 upper bound < 70%; otherwise "borderline" (`preregistration.md` Q2.6; the two-sided CI95 is by design, OD-40).
- **Plan change:** an "overhead-bound" dLLM path → no speed claims for it until the loop is optimized; a Q2.3 (ii) "Yes" → E3a-2 reports seconds per item next to forwards per word. A Dream sweep that stops before its OOM batch is reported as such, not as "no crossover".
- Style source: reviewer E0/E2.

### F2.7. Estimated straggler waste in static batches

- **Title:** "Estimated share of forward passes wasted waiting for the slowest request in a static batch, from batch-1 traces (no extra GPU time)"
- **x:** batch size B (2 to 64), log₂ scale.
- **y:** wasted forward fraction (0–1): for Fast-dLLM v2 τ 0.9, Σ over sub-blocks (max − mean of the per-row decode forwards in `subwindow_nfe`) ÷ Σ max; for the AR, (max − mean `out_tokens_content`) ÷ max.
- **Encodings:** color = model (Fast-dLLM v2, Qwen2.5-7B AR, Llama-3-8B AR); line style = language; band = 95% Monte Carlo interval over 10,000 random batches (OD-38); LLaDA and Dream are noted in the legend as "0 by construction (fixed steps)".
- **Legend:** model; language; band; "0 by construction" note for full-canvas models.
- **Panels:** columns = benchmark (MGSM, FLORES).
- **Answers:** Q2.5 (descriptive); issue #12's straggler hypothesis.
- **Yes / no reading:** descriptive. A higher Spanish curve would mean that batching costs a threshold dLLM more in Spanish [hypothesis until estimated].
- **Plan change:** none; it explains Q2.4. A large estimated waste could motivate the HF continuous-batching AR curve as an engine ceiling [proposed, optional; OD-80].
- Style source: BlockServe 2607.08930 Fig. 4.

---

## E3a: parallelism and published planners

### F3a.1. Score relative to k = 1 vs tokens per step

- **Title:** "Score relative to each language's own k = 1 point vs tokens per step (top-k × co-reveal), Spanish vs English"
- **x:** tokens per step k ∈ {1, 2, 4, 8} (`k_tokens_per_step`), log₂ scale.
- **y:** score(k) − score(k = 1) in the benchmark's unit (accuracy pp; chrF++), with CI95 bands; a secondary y-tick scale in % of the k = 1 score [proposed].
- **Encodings:** es and en lines (color); band = CI95; the k = 4 DiD with its decision label printed in each panel; a dotted horizontal band at ±δ.
- **Legend:** language (es, en); CI95 band; δ band; decision label per panel.
- **Panels:** rows = model (Fast-dLLM v2, LLaDA; Dream, Nemotron in tier 2); columns = benchmark (MGSM, FLORES, IFEval for block models).
- **Answers:** Q3a.1.
- **Yes:** at k = 4 the es line lies lower than the en line, with the DiD's Holm-adjusted p < 0.05 and the estimate below 0. **No:** the DiD's CI90 lies inside ±δ (unadjusted). Otherwise "Reverse" or "Inconclusive" as in `preregistration.md` §2.2.
- **Plan change:** "Yes" → Spanish quality is more sensitive to parallelism; E3b motivated on quality grounds. Q3a.1 and Q3a.2 both "No" → E3b loses its Spanish motivation (human decides whether it still runs; OD-6).
- Style source: ParallelBench 2510.04767 Figs. 3, 7.

### F3a.2. Broken words per 100 words vs k

- **Title:** "Broken words per 100 words vs tokens per step, Spanish vs English, by type (non-word, splice, duplicate)"
- **x:** k ∈ {1, 2, 4, 8} (categorical), es and en bars side by side.
- **y:** broken words per 100 scored words (`bw_broken` ÷ `bw_scored_words`, pooled ratio; OD-25).
- **Encodings:** stacked bars by subtype (`bw_nonword`, `bw_splice`, `bw_duplicate`); total with CI95 whisker; hatch = language.
- **Panels:** rows = model; columns = benchmark.
- **Legend:** subtype, language; footer: validation-gate status per language (precision, recall, kappa); τ_Z.
- **Answers:** Q3a.2.
- **Yes:** from k = 1 to k = 4 the es total rises more than the en total, with a Holm-adjusted p < 0.05 and the estimate above 0. **No:** the DiD's CI90 lies inside ±1 broken word per 100 words.
- **Plan change:** "Yes" → H-001's contrast holds on standard benchmarks; E3b motivated. "No" → E3b's Spanish-specific motivation weakens. If the validation gate fails in a language, the figure is labelled exploratory.
- Style source: new.

### T3a.1. E3a-1 decision table at k = 4

| Model | Benchmark | Outcome | DiD at k = 4 (es − en) | CI95 (unadjusted) | Holm-adjusted p | SDE, Holm (§4) | Planning verdict at n (§4) | δ | Decision label (§2.2) |
|---|---|---|---|---|---|---|---|---|---|
| Fast-dLLM v2 | MGSM | score (pp) | | | | | | 5 pp | |
| Fast-dLLM v2 | FLORES | chrF++ | | | | | | 2 | |
| Fast-dLLM v2 | IFEval | `ifeval_prompt_strict` (pp) | | | | | | 5 pp | |
| LLaDA | MGSM | score (pp) | | | | | | 5 pp | |
| LLaDA | FLORES | chrF++ | | | | | | 2 | |
| Fast-dLLM v2 | MGSM / FLORES / IFEval | broken words per 100 words | | | | | | 1 | |
| LLaDA | MGSM / FLORES | broken words per 100 words | | | | | | 1 | |
| Dream, Nemotron (tier 2, own family) | as above | as above | | | | | | | |
| Per-word matching check (Q3a.1) | per row | label changes? (yes / no) | | | | | | | |

- **Answers:** Q3a.1 (score rows), Q3a.2 (broken-word rows).
- **Yes / no:** as F3a.1 and F3a.2; the label column is the decision, with the labels of `preregistration.md` §2.2. The planning column is printed beside it and never changes it.
- **Plan change:** as F3a.1 and F3a.2.
- Style source: reviewer E3.

### T3a.2. Validity per language and cell

| Model | Cell (`planner_count_rule`, `k_tokens_per_step` or `tau`) | Lang | `tpf_content` (TPF content) | `tpf_raw` (TPF raw) | Truncation % (`truncated`) | Extraction failures % (`mgsm_extraction_failed`, `mmlu_extraction_failed`) | Exposure: `exp_cocommitted_words` ÷ `exp_multipiece_words` [CI95] | % of multi-token words crossing a block or sub-block edge (`exp_cross_edge_words` ÷ `exp_multipiece_words`) | Share of forced tokens past first EOS (DT3, derived) | Q3a.3 gate (k = 4 row only) |
|---|---|---|---|---|---|---|---|---|---|---|
| Fast-dLLM v2 | k = 1 | es | | | | | (0 by construction) | | | — |
| Fast-dLLM v2 | k = 2 / 4 / 8 | es | | | | | | | | (k = 4 row) |
| Fast-dLLM v2 | τ = 0.9 | es | | | | | | | | — |
| Fast-dLLM v2 | each | en | | | | | | | | — |
| LLaDA | k = 1 / 2 / 4 / 8 | es / en | | | | | | | | (k = 4, es) |
| Dream, Nemotron (tier 2) | each | es / en | | | | | | | | |

Footer: the Q3a.3 gate uses the k = 4 Spanish exposure of the main-run cells V2-k4 and LL-k4 on non-pilot items; the rule and its threshold (10%) are in `preregistration.md` Q3a.3. Who decides between the point estimate and a human zone is OD-44.

- **Answers:** Q3a.3 (the gate) and the validity of every E3a cell.
- **Yes (gate passes):** Spanish exposure at k = 4 ≥ 10% [proposed threshold, OD-44]: E3b runs for that model. **No (gate fails):** it does not run for that model. The CI95 is printed beside the point estimate.
- **Plan change:** gate fails → no E3b for that model. Validity: a cell whose `tpf_content` does not increase with k, or whose truncation exceeds 1% in Spanish, is flagged before its decision rows are read. A cell with a large share of tokens past EOS is read with that caveat (DT3).
- Style source: reviewer E3.

### F3a.3. Planner frontier

- **Title:** "Score vs forward passes per output word for published planners, by model and language (with seconds per item once timing exists)"
- **x:** forwards per word (cell; `nfe_total` ÷ `out_words`), log scale. A second version of the figure uses `wall_s` per item (s, log) once timing exists.
- **y:** score in the benchmark's unit, CI95.
- **Encodings:** one curve per planner (model default, top-k, `threshold`, `factor`, EB-Sampler, PARD, DUS) through its 2–3 budget points; marker shape = `planner_count_rule` × `planner_grouping_rule`; planners without a mapped family are labelled `published-only` (OD-81); the ordering score (`planner_ordering_score`) is a third axis, shown as a separate marker, not as a planner (OD-82). The Spanish-best planner at each cost level highlighted; vertical dotted lines at the two decision cost levels (Spanish top-k k = 2 and k = 4 forwards per word).
- **Panels:** rows = model (Fast-dLLM v2, LLaDA; Dream tier 2); columns = language (es, en); a separate figure per benchmark.
- **Legend:** planner (marker shape), ordering score, language, cost-level lines, "unique best" highlight.
- **Answers:** Q3a.4. The top planner at each level is the argmax of the full-sample Spanish score, fixed once (D4); the per-planner tests use the α of `preregistration.md` Q3a.4 (OD-48).
- **Yes (unique best):** at a cost level, the fixed top planner is "top ahead" of every other planner that reaches that level (one-sided test, α as in Q3a.4), so the level's label is "unique best". **No (not unique best):** at least one other planner is "tied within δ" or "inconclusive" at that level. "Tied within δ" for every other planner means the top planner's margin is inside ±δ at that level. A planner that does not reach a level has no label there ("not reached").
- **Plan change:** the Spanish-best planner at each level is the baseline Stage 2 must beat in Spanish; "tied" → no published planner is preferred in Spanish at that cost; "inconclusive" → no claim at that level.
- Style sources: Sakurai 2610.31576; Fast-dLLM v2 Fig. 4.

### T3a.3. Forwards to reach a fraction of k = 1 quality, and Spanish regret

| Model | Benchmark | Planner (`planner_count_rule`, `planner_grouping_rule`, or `planner_published_name`) | Lang | Forwards per word to reach 90% of k = 1 score | 95% | 98% | Level label at c₁ / c₂ (§2.2 and Q3a.4) | English-chosen at c₁ / c₂ | Spanish regret R at c₁ [CI95] | R at c₂ [CI95] | Q3a.5 label |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fast-dLLM v2 | MGSM | model default | es | | | | | | | | |
| | | top-k | es | | | | | | | | |
| | | `threshold` | es | | | | | | | | |
| | | `factor` | es | | | | | | | | |
| | | EB-Sampler (`published-only`) | es | | | | | | | | |
| | | PARD (`published-only`) | es | | | | | | | | |
| | | DUS (if applicable; `published-only`) | es | | | | | | | | |
| | | (each planner) | en | | | | | | — | — | — |
| Fast-dLLM v2 | FLORES, IFEval | (as above) | es / en | | | | | | | | |
| LLaDA | MGSM, FLORES | default, top-k, `factor`, EB-Sampler, DUS | es / en | | | | | | | | |

Definition of "forwards to reach X%": the smallest measured forwards per word, among the planner's points, whose score is ≥ X% of that language's k = 1 score, with no interpolation (Sakurai Table 27 definition, reported by agent, unverified); "not reached" otherwise.

Q3a.5 English cost level: a cost level is defined by top-k with k = 2 or k = 4 (the anchor cells); the English level of each cell is its English forwards per word of the same top-k cell [`preregistration.md` Q3a.5; OD-49]. Regret R = S_es(p*_es) − S_es(p*_en), both selections inside every resample (R ≥ 0 by construction; OD-83).

- **Answers:** Q3a.4 (reach columns and level labels), Q3a.5 (regret columns).
- **Yes (Q3a.5 "carries over"):** the 95th percentile of R is below δ. **No ("does not carry over"):** the 5th percentile of R is above 0 and R̂ ≥ δ. **Inconclusive:** otherwise. The labels are exclusive, in that order.
- **Plan change:** "carries over" → English rankings usable in Spanish at these costs; "does not carry over" → Stage 2 tunes and ranks planners in Spanish. MGSM regrets will mostly read "inconclusive" at n = 250 (a property of n, `preregistration.md` §3.3).
- Style source: Sakurai Table 27.

---

## E3b: what gets committed together

### F3b.1. Forest plot at k = 4

- **Title:** "Paired difference of each grouping arm vs co-reveal at top-k k = 4: broken words per 100 words and score, Spanish and English"
- **y (rows):** arms: `one-per-word`, `random-paced`, no-adjacent-pair, shifted-boundary placebo (tier 1); `word-serial`, `word-gated`, DUS, SetCommit (selection only), PARD (tier 2, when run); one row group per benchmark.
- **x (left column):** arm − `co-reveal`, broken words per 100 words, with CI95; vertical line at 0 and a shaded band at ±1.
- **x (right column):** arm − `co-reveal`, score (pp or chrF++), with CI95; a dashed line at −δ (the guard margin).
- **Encodings:** color = language (es, en); the Q3b.2 contrasts (`one-per-word` vs each control) shown as bracketed differences on the right margin with their labels.
- **Legend:** language; arm; band at ±1 (broken words); dashed line at −δ (guard); bracket = Q3b.2 contrast.
- **Panels:** one panel per model family (block: Fast-dLLM v2; full canvas: LLaDA; Dream in tier 2), never pooled.
- **Answers:** Q3b.1, Q3b.2, Q3b.3.
- **Q3b.1 labels** (Δ = BW(`one-per-word`) − BW(`co-reveal`); the guard is per `preregistration.md` Q3b.1, three states per guard benchmark, unadjusted, combined across guards). The printed label is one of: **Yes, guard passed** (adoption candidate: Δ Yes and the 5th percentile of the score difference > −δ on every guard benchmark); **Yes, quality harm shown** (Δ Yes and, on some guard benchmark, the 95th percentile < −δ: not adopted); **Yes, quality not shown either way** (Δ Yes; the guard is neither passed nor shown to fail: no quality claim, no cost claim; whether it may be adopted is OD-52); **No**, or **No (effect below δ)** when Δ's CI90 lies inside ±1 (the guard is not evaluated); **Reverse**; **Inconclusive**.
- **Q3b.2 labels** (Δ_adj = BW(`one-per-word`) − BW(no-adjacent-pair); Δ_plc = BW(`one-per-word`) − BW(shifted-boundary placebo); Holm m = 8; δ = 1), in this order [OD-53]: **No (adjacency)** if CI90 of Δ_adj ⊂ (−1, +1) (the note "placebo also differs" is added when Δ_plc is Yes); **No (any boundary-like constraint)** if CI90 of Δ_plc ⊂ (−1, +1); **Reverse** if Δ_adj or Δ_plc is Reverse after Holm (naming the contrast); **Yes (word identity matters beyond adjacency)** if both are Yes; **Inconclusive** otherwise.
- **Q3b.3 labels:** the DiD of the `one-per-word` reduction, es minus en, with the §2.2 labels (Yes: the es reduction is larger, Holm-adjusted p < 0.05; No: CI90 inside ±1). The SD uses ρ = 0.3–0.5 (OD-75).
- **Yes (Q3b.1, "passed"):** in es, `one-per-word`'s broken-word CI95 is entirely below 0 (Holm-adjusted p < 0.05) and its score guard passes on every guard benchmark. **No:** its broken-word CI90 lies inside ±1.
- **Yes (Q3b.2):** `one-per-word` lies below both no-adjacent-pair and the placebo (Holm). **No (adjacency):** `one-per-word` vs no-adjacent-pair lies inside ±1.
- **Yes (Q3b.3):** the `one-per-word` reduction is larger in es than in en. **No:** inside ±1.
- **Plan change:** Q3b.1 "Yes, guard passed" plus Q3b.2 "Yes" → build word-aware planners (tier 2) for Stage 2; Q3b.2 "No (adjacency)" → Stage 2 uses generic anti-adjacency planners; Q3b.1 "Yes, quality harm shown" → the word rule is not adopted; Q3b.1 "Yes, quality not shown either way" → no quality claim, adoption open (OD-52); Q3b.1 "No" → tier-2 word rules deprioritized. The en column stays empty until the English arms (tier 2) run [proposed priority, OD-50].
- Style source: reviewer E3.

### T3b.1. Arm validity

| Model | Arm (`planner_grouping_rule`) | Lang | Benchmark | `tpf_content` (realized) | `tpf_raw` (realized) | Shortfall rate (`shortfall_steps` ÷ `steps_total`) | Mean shortfall positions per item (`shortfall_positions`) | Extra forward passes from the shortfall (`nfe_total` of the arm − `nfe_total` of `co-reveal`) [CI95] | Note |
|---|---|---|---|---|---|---|---|---|---|
| Fast-dLLM v2 | `co-reveal` | es | MGSM / IFEval | | | 0 by construction | 0 | 0 (reference) | |
| Fast-dLLM v2 | `one-per-word` | es | MGSM / IFEval | | | | | | |
| Fast-dLLM v2 | `random-paced` | es | MGSM / IFEval | | | | | | |
| Fast-dLLM v2 | no-adjacent-pair | es | MGSM / IFEval | | | | | | |
| Fast-dLLM v2 | shifted-boundary placebo | es | MGSM / IFEval | | | | | | |
| LLaDA | (same arms) | es | MGSM / FLORES | | | | | | |
| (English rows, tier 2) | | en | | | | | | | |

- **Answers:** validity of E3b (no decision rule).
- **Yes / no reading:** an arm whose realized `tpf_content` is far below 4 or whose extra forward passes are large changes cost as well as grouping; its Q3b rows are read with that caveat. Shortfall rule: reveal fewer and report [decided: option A].
- **Plan change:** none automatic; a large shortfall is reported next to every Q3b result for that arm.
- Style source: reviewer E3.

### T3b.2. Qualitative examples (for the paper; no decision value)

Columns are the fields of `bw_detail` (one list entry per broken word; `results-schema.md` column `bw_detail`), with the item and arm fields of the row.

| Model (`model_key`) | Arm (`planner_grouping_rule`) | Lang | Item id (`item_id`) | Broken word (`bw_detail.word`) | Intended word (`bw_detail.label`, annotator) | Pieces (`bw_detail.pieces`) | Commit forward of each piece (`bw_detail.commit_fwd`) | Pieces committed in the same forward? (`bw_detail.same_forward`) | Subtype (`bw_detail.subtype`) |
|---|---|---|---|---|---|---|---|---|---|
| | | | | | | | | | |
| | | | | | | | | | |
| | | | | | | | | | |

Selection rule [proposed: spec-writer]: up to 3 examples per model × arm × language, drawn at random (fixed seed) from the human-labelled broken words (`bw_detail.label` not null), not picked by hand.

- **Answers:** illustration only.
- **Yes / no reading:** none.
- **Plan change:** none.
- Style source: ITA 2610.16516.
````

---

## Appendix B. `spec-final/open-decisions.md`: full new text (phase 2 replaces the file with this text)

Old file: `spec-final/open-decisions.md`, sha256 `242f285e6214adb664f0475ec6d7fa21bcfe7b1af28460073632bab36aa8c259`. The block below is the new file, without its outer fence.

````markdown
# Open decisions: what a human must still decide or fix

> Written 2026-11-02 by the spec-writer agent from the decision files at commit `ea75b8c7b0a9411c96e9d6d0853003cb93a051b0`; revised 2026-11-02 for the phase-1 proposals (`reviews/2026-11-02-proposals/`) and Ciro's decisions D1–D6 on the review. No human has reviewed this file. Order: decided items (§0), conflicts (§1), blockers (§2), non-decided items most important first (§3), budget cut options (§4), arguments about decided items that I kept unchanged (§5), what I could not complete (§6). IDs `OD-n` are referenced from `spec.md`, `preregistration.md`, `results-schema.md` and `shells.md`. Items marked "amended" keep their number; their text changed on 2026-11-02.

## 0. Decided on 2026-11-02 (closed here; the text is in the named file)

| ID | Decision | Effect in the spec |
|---|---|---|
| D1 | Dream batch sweep kept (Q2.4, third full-canvas pair). Ciro's decision recorded in `decisions/04` §7; `decisions/01` (Q2.3, Q2.4) and `decisions/03` §1 corrected to match. | `spec.md` Q2.3, Q2.4, §9, §12.3; `shells.md` F2.2, T2.2, F2.6. The cost is in §4 (4.2 h at B ≤ 4). **No CONFLICT-n remains.** |
| D2 | "No" means the 90% CI (unadjusted) lies inside ±δ. The Holm-adjusted equivalence test (OD-61) is a sensitivity column only. "Cannot decide at this n" is a planning caveat that never overrides an observed label (OD-29). | Closes **OD-29** and **OD-61**. `preregistration.md` §2.2 has one precedence table; `shells.md` prints the planning verdict in its own column. |
| D3 | Q3b.1 guard in three outcomes, judged against −δ: guard passed (lower bound above −δ); harm shown (upper bound below −δ, blocks adoption); not shown (inconclusive on quality, no cost claim). | `preregistration.md` Q3b.1; `spec.md` Q3b.1; `shells.md` F3b.1. Whether "not shown" may be adopted is **OD-70** (needs Ciro). The guard reach is **OD-52**. |
| D4 | Q3a.4 fixes the top planner once, from the full sample, and tests each other planner against it, one-sided, as an intersection-union test. Analysis change only. | `preregistration.md` Q3a.4 (α is **OD-48**, needs Ciro); `shells.md` F3a.3, T3a.3. |
| D5 | Gate thresholds (OD-10, OD-33, OD-40, OD-44) and the preregistration are approved and frozen by commit SHA **before the pilot**. The exposure gate's human zone gets a default. | Blocker §2 (freeze). The default is **OD-44** (needs Ciro: its text conflicts with Task 1, see CONFLICT-1). |
| D6 | Optimized engines stay out of scope (Q2.7). dInfer and Uno are restated with the sourced wording (dInfer: algorithmic and system changes together, on LLaDA-MoE; Uno: "practical acceleration should be evaluated at realistic batch sizes"). | `spec.md` Q2.7; the errata of `decisions/01` (review §2) are applied there. |

Context for the cut discussion: Ciro wants no new runs added while the spec is finished. Budget cuts are discussed after the spec is final and Juan has been tagged.

## 1. Conflicts

**Decision files.** No open `CONFLICT-n` from `decisions/`. The near-conflicts I checked, and how each resolves:

| Where | Apparent conflict | Resolution |
|---|---|---|
| `decisions/01` Q2.3, Q2.4 and `decisions/03` §1 (Dream batch sweep) | "batch 1 only, no batch sweep" vs "batch sweep" (`decisions/04` §7) | **D1, 2026-11-02:** the sweep is kept; the three files are corrected (`decisions/01` line 88; `decisions/03` line 21). Resolved. |
| `decisions/01` Q2.2 | The question text names "the threshold cells of the other dLLMs" (decided 2026-11-01); the scope note limits the rule to Fast-dLLM v2 and Nemotron (decided 2026-11-02) | Later date wins: only the threshold models. The optional `LL-b32-t0.9` point, if run, is descriptive in Q2.2. |
| `decisions/04` §7 vs `decisions/01` Q2.9 | LLaDA at 1 token per step vs 2 tokens per step | Recorded consistency fix (2026-11-02): 2 tokens per step. |
| `decisions/01` Q2.4 vs `decisions/02` §1.3 | "at least 3 timing repeats" vs "5 warmup + 10 measured runs" | Not a conflict: 10 ≥ 3; this spec uses 5 + 10. |
| `decisions/03` §2 table vs §4 (Dream) | The table lists "top-k 50"; the decided recipe in §4 lists T 0.1, top-p 0.9, entropy, 2 seeds, without top-k | Not a conflict (an omission). The table row is unlabelled, so [proposed] per the file header: **OD-14**. |
| `decisions/01` E3a-1 | k = 1 decided in the sweep; "keep k = 1 only on a subsample" | The subsample is explicitly "not decided", a cut option (§4, X5). |
| `decisions/01` Q3b.1 vs `decisions/05` F3b.1 | Q3b.1 is "in Spanish"; F3b.1 shows "es and en" | Not a conflict: the English panel serves Q3b.3 (tier 2). Priority of the English arms: **OD-50**. |
| `decisions/03` §2 vs §4 (LLaDA optional point) | "Optional: block 32 + threshold 0.9" vs "Threshold: not used under pure diffusion" | Not a conflict: the optional point is block 32, not pure diffusion. |
| `decisions/02` §3 vs `decisions/01` Q2.1 | "No: it lies within a margin" vs "No: the 90% CI lies inside ±δ" | Not a conflict: `02` makes `01` precise (and D2 fixes it). |

Human step H10: confirm this reading.

**Conflicts between phase-1 proposals (awaiting Ciro; not in the decision files).**

| ID | Conflict | Sides | Needed |
|---|---|---|---|
| CONFLICT-1 | **Exposure gate (Q3a.3).** Task 1 (P9) lets the point estimate decide, with no human zone. Task 3 (P22) keeps a zone, defaulted to "E3b runs unless the upper 95% bound is below 10%". D5 says the zone "gets a default", so Task 1's deletion goes beyond D5's wording. | Point estimate, no zone (11–18 h per model saved if the point is below 10%); zone default (E3b runs more often). | Ciro picks one. See **OD-44**. |
| CONFLICT-2 | **Q2.3 primary.** OD-35 (proposed) makes the es−en interaction the primary, with per-language speed secondary. Task 1 (P18) makes per-language speed part (i) a decision with its own family (m = 12). | Keep OD-35 with (i) as a secondary family; or make (i) and (ii) co-decisions in separate families. | Ciro. See **OD-68**. |
| CONFLICT-3 | **Q2.4 numerator.** Task 1 (P21 summary) keeps the decided numerator (forced-length tokens ÷ tokens per word). Its outcome text (E13) defines words/s as "words before each item's first end-of-text token". The two cannot both be the primary. Task 1's own tables also disagree on whether OD-78 (= OD-37 here) needs Ciro. | Numerator as decided (primary); pre-EOS words/s as sensitivity (the summary's reading). | Confirm; the Task 1 text must be fixed before phase 2. See **OD-37**. |
| CONFLICT-4 | **Planning ρ.** Task 1 (P26) says ρ = 0.3–0.5 needs no Ciro; Task 3 (P17) says it changes Q3b.3 and Q2.8 verdicts, so it does. | Keep ρ = 0 as the conservative case and ρ = 0.3–0.5 as the stated one; or fix ρ = 0. | Ciro. See **OD-75**. |

Human step H10: confirm this reading.

## 2. Blockers (nothing in the affected part can run until these are done)

| ID | Blocker | Blocks | Who acts |
|---|---|---|---|
| OD-1 | **Budget.** The decided tier-1 scope is about 729–774 L4-hours under the cost model of `spec.md` §12 as recomputed in Task 3 (base 721 h plus optional items), against about 260–280 available [hypothesis, both]. No decided item was cut in this spec. A human chooses cuts after the pilot (§4) | everything after the pilot | team |
| OD-2 | **Broken-word validation labels.** 0 of 50 Spanish human labels and no English sheet exist; the gate needs about 100 flagged + 400–800 random unflagged multi-token words + 100 double-labelled words per language | decisions of Q3a.2, Q3b.1–Q3b.3 (runs can proceed; re-scoring only) | two students per language |
| OD-3 | **FLORES+ access (amended).** `openlanguagedata/flores_plus` is gated. The sizes 1012 (devtest) and 997 (dev) come from a vault note and are labelled "reported", not checked on the Hub; splits are unknown until access is granted | E0, every FLORES cell, the Q2.1/Q2.8/Q3a.1 FLORES decisions | one human with an HF account |
| OD-63 | **lm-eval replay is untested.** Scoring through a "replay" model is decided but must first pass a CPU test (`mgsm_native_cot_es --limit 3`); otherwise the scorers are re-implemented by copying lm-eval's regex and checkers [decided: Ciro, 2026-11-02, test later] | all scoring | developer |
| OD-65 | **Results CSV review.** `results-schema.md` is a shared contract; per `AGENTS.md` it needs one human review before code depends on it. Phase 2 applies the Task 2 column names (OD-93 lists the open columns) | WP-L, all shells | human reviewer |
| OD-4 | **Nemotron GPU gate** (Q2.8 is [agent's call], conditional). Not run; the 8B download (about 17 GB) needs approval; its revision is not pinned (candidate `16c67f05...`, reported by agent). Status of Q2.8: **conditional, not yet decidable** | Q2.8; Nemotron cells in E0, E2, E3a | human-run GPU test |
| OD-69 | **Pilot-settable values approved before the pilot** (priority order of §12.3, pilot hold-out default, the pilot-settable list of `preregistration.md` §7, the pilot set's seeded list and its hash). Needs Ciro. | the pilot GPU job | Ciro, then the freeze |
| OD-70 | **E3a-2 calibration grid** (values fixed before the pilot; see §3.1). Needs Ciro. | E3a-2 calibration in the pilot | Ciro |
| — | **Freeze (D5).** `preregistration.md` (with every gate threshold: OD-10, OD-33, OD-40, OD-44, and the items above) is approved and frozen by commit SHA before the pilot GPU job. The approval line goes in the file header. | the pilot GPU job | Ciro, then the developer records the SHA in `deviation-log.md` |
| — | **Harness work** per experiment (`spec.md` §10): dataset converters, scorers, language metrics, statistics, results CSV for E2 quality; timing mode and batched dLLM decoding for E2 timing (including Dream's batch sweep, D1); `topk` for block models and exposure metrics for E3a-1; the planner-interface PR for E3b | each experiment | developers (PRs for shared contracts) |
| — | **Approvals** (`AGENTS.md`): downloads over 2 GB; every GPU job; adding the approved dependencies to `pyproject.toml` | all GPU runs | human |

## 3. Non-decided items ([proposed], [pending], [agent's call]), most important first

"Default" is what `spec.md` and `preregistration.md` use until a human decides. "Needs Ciro" marks an item that a proposal could not settle without a human decision.

### 3.1 Items that change what a result can decide

| ID | Item | Label | Default used | Where |
|---|---|---|---|---|
| OD-29 | **SDE definition and verdict rule: closed by D2.** The planning verdict ("can decide", "depends", "cannot decide at this n") is a caveat printed beside the observed label and never overrides it. The primary "No" reach is the unadjusted CI90 reach, 2.93 × SD/√n; the Holm-TOST reach is a sensitivity column; the guard reach is one-sided, 2.49 × SD/√n (Task 1 P3). Formulas and the regenerated table: `preregistration.md` §4. Nothing left to decide except the freeze (§2). | [closed: D2, 2026-11-02] | as §0 | `preregistration.md` §4; `spec.md` §2.8 |
| OD-61 | **Holm-adjusted TOST: closed by D2.** It is a sensitivity column beside "No" ("No (Holm-TOST sensitivity)"), not a label (OD-61 as proposed would have changed the label). | [closed: D2, 2026-11-02] | as §0 | `preregistration.md` §2.2 |
| OD-44 | **Exposure threshold and gate rule for E3b** (Q3a.3): the threshold is 10% of Spanish multi-token words co-committed at k = 4. Rule: **point estimate** (Task 1: E3b runs iff Ê ≥ 10%; no zone) or **zone default** (Task 3: E3b runs unless the upper 95% bound is below 10%). Decisive inputs: the main-run k = 4 cells V2-k4 and LL-k4 on non-pilot items. Needs Ciro (CONFLICT-1). Changes E3b in 11–18 h per model. | [proposed; needs Ciro] | the point-estimate rule of `preregistration.md` Q3a.3 until decided | Q3a.3; `shells.md` T3a.2 |
| OD-52 | **Q3b.1 guard (amended).** Three states per guard benchmark, unadjusted, judged against −δ (D3): passed / harm shown / not shown; combined across guards. **Needs Ciro, (a):** may a "not shown" guard be adopted (cost claim allowed)? **(b):** the guard reach is one-sided and unadjusted (MGSM 3.5–6.1 pp; IFEval 2.4–4.1 pp, which can decide; FLORES 0.23–0.47 chrF++), or Holm-adjusted (m = 4). Task 1 and Task 3 both use the unadjusted reach; (b) is the choice Task 3 flags. | [proposed; needs Ciro (a) and (b)] | three states, unadjusted; "not shown" is not adopted | Q3b.1; `shells.md` F3b.1 |
| OD-10 | **Pilot held out or not** (amended: the default is fixed at approval, Task 1 P11). Held out by default: every n drops by 50 (MGSM 200, MMLU-ProX 538, FLORES 962, IFEval 491), and pilot items are excluded from every main analysis. X14 (do not hold out) is available only before the pilot starts (§4). | [proposed; fixed at approval (freeze, §2)] | held out | `spec.md` §2.2, §2.8; `preregistration.md` §5.8 |
| OD-11 | Use MMLU-ProX validation (70) and FLORES+ dev (997) as pilot splits for those benchmarks, so their test n is not reduced | [proposed: spec-writer] | not adopted until approved | `spec.md` §2.2 |
| OD-33 | **E3 floor gate** (Q2.1), amended: the dLLM's Spanish score at its primary point < 0.5 × its AR's Spanish score, on MGSM, FLORES or IFEval (the E3 benchmarks). The MMLU-ProX chance clause (< 15%) is dropped: it can never take effect, since MMLU-ProX is not checked by the gate. Point estimates on main-run inputs; pilot values are previews. Needs Ciro to confirm the value and the deletion. | [proposed; needs Ciro] | the 0.5 × AR rule on E3 benchmarks | Q2.1; `preregistration.md` Q2.1 |
| OD-68 | **Q2.3 part (i): per-language speed as a decision** (new). θ = mean log(t_dLLM / t_AR) per language, Yes side negative, δ = log 1.10, own family m = 12 (16 with Nemotron). The decided Q2.3 has two parts and one needs a rule (Task 1 P18). **Needs Ciro**, and it conflicts with OD-35 (CONFLICT-2). | [proposed; needs Ciro] | part (i) reported as a column, its label withheld until decided | Q2.3; `shells.md` T2.2 |
| OD-35 | **Q2.3 primary outcome** (amended): the es − en difference of log time ratios is the primary (decided question's interaction); "the dLLM is faster" per language is secondary here. Changes with OD-68. | [proposed: spec-writer; conflicts with OD-68] | as stated, pending OD-68 | Q2.3 |
| OD-83 | **Q3a.5 regret selects the planners inside every resample** (new). Each resample re-selects the best planner of each side, so R ≥ 0 by construction and the "carries over" rule depends on that choice (Task 3 P35). The fix (fix the top planner from the full sample, as D4 does for Q3a.4) is a change to a rule. **Needs Ciro.** | [flag; needs Ciro] | as stated (both selections inside every resample) | Q3a.5; `shells.md` T3a.3 |
| OD-48 | **Q3a.4 labels and α** (amended): the top planner is fixed from the full sample (D4). Per other planner: one-sided α = 0.025 / m with m = 5 (the Holm family of §6), giving "top ahead"; "tied within δ" if CI90 of d_j ⊂ (−δ, +δ). **Needs Ciro:** α = 0.025 / m (Task 1, 1.15% false "unique best" for two planners under ties) or α = 0.025 unadjusted (4.9%). The per-comparison α is part of the question. | [proposed; needs Ciro] | α = 0.025 / m | Q3a.4; `shells.md` F3a.3 |
| OD-49 | **Q3a.5 regret rule, amended**: "carries over" if the 95th percentile of R < δ; "does not carry over" if the 5th percentile > 0 and R̂ ≥ δ; otherwise "inconclusive" (exclusive, in that order). Anchor cells for the English level (top-k k = 2 and 4, the English forwards per word of the same cell). The sizing by simulation is in `preregistration.md` §3.3. | [proposed: spec-writer] | as stated | Q3a.5 |
| OD-75 | **ρ for the planning SDE of the DiD rows** (new; merges Task 1 OD-82 and Task 3 OD-77). ρ = 0.3–0.5 (stated; Q3b.3 SD = √(2(1 − ρ)) × within-language SD: factor 1.00–1.18) or ρ = 0 (conservative; Q3b.3 "depends"; Q2.8 MMLU-ProX "cannot decide"). **Needs Ciro** (CONFLICT-4). | [proposed; needs Ciro] | ρ = 0.3–0.5 as stated | `preregistration.md` §4; Q3b.3; Q2.8 |
| OD-37 | **Q2.4 numerator, amended**: words/s = Σ forced-length output words (decided numerator: forced-length tokens ÷ tokens per word, equal compute per item for both sides). Sensitivity, no label: words/s counting only words before each item's first EOS. The share of forced tokens past EOS is reported per cell (DT3). Its outcome text must be made consistent first (CONFLICT-3). **Needs Ciro** to confirm. | [proposed: spec-writer; needs Ciro (confirm)] | the decided numerator | Q2.4; `shells.md` F2.2 |
| OD-34 | **Q2.3 timing set, amended**: MGSM-0 (all 250/lang) and FLORES (all 1012/dir) for the rule; MMLU-ProX and IFEval on 100-item subsamples (descriptive); 5 warmup items; each item timed once. **Dream timing seed:** seed 0 only (argued in the code: one seed for timing) or both decided seeds (Task 3 P9). Timing with seed 0 narrows the decided "2 seeds" for timing only; **needs Ciro**. On 100-item subsamples Q2.3 cannot decide (SDE 11–23%) | [proposed; Dream seed needs Ciro] | seed 0 for Dream timing | Q2.3; `spec.md` §9 |
| OD-84 | **F2.3 forced-length timing** (128, 256, 512 tokens, batch 1; new). Not in the cost table: about 19 h at 100 items per language, about 10 h at 50. The 512 point overlaps Q2.4's batch 1 (counted once). **Needs Ciro**: whether F2.3 is in the budget. | [proposed; needs Ciro] | not budgeted (the base is 721 h) | `shells.md` F2.3; §4 |
| OD-88 | **Kernel share: sum or union of kernel time** (new; Task 2 P16). The decided wording of Q2.6 says "sum kernel durations", which double-counts when kernels overlap; `gpu_kernel_overlap_s` measures how much. Option A (keep the sum, check the overlap); option B (union; changes a decided wording). **Needs Ciro**; the overlap is unknown until a profile of the L4 loop is read. | [proposed; needs Ciro] | option A (sum) | Q2.6; `results-schema.md` `gpu_kernel_share` |
| OD-89 | **Tokens per word: canonical re-tokenized count or the generated (committed) tokens** (new; Task 2 P3). The canonical count (`retok_tokens`) is one definition for every row; the generated-token count can differ, and the gap `Σ out_tokens_content ÷ Σ retok_tokens` is unknown for each dLLM (a diagnostic). **Needs Ciro** (a judgment call). | [proposed; needs Ciro] | canonical (`retok_tokens`) | Q0.1, Q2.4; `results-schema.md` `tokens_per_word` |
| OD-71 | **Q2.2 secondary: log(1 / content TPF)** (new; Task 1 P20). The es − en contrast of log(1 / content TPF) is shown beside the primary forwards-per-problem contrast, with its CI, without a label. It is not co-primary, because the decided primary is forwards per problem and one primary per question holds (`decisions/02` §3). | [proposed] | secondary row, no label | Q2.2; `shells.md` F2.5 |
| OD-73 | **Two 5 pp flags** (new; Task 1 P23, P24): truncation imbalance (DT5: the difference in the truncated share between dLLM and AR at 5 pp, printed beside the primary; the §5.2 sensitivity) and MMLU-ProX extraction asymmetry (DT6: the symmetric regex beside the lm-eval primary, flagged at 5 pp). Both change no label. **Needs Ciro** (flags added to the decided analysis). | [proposed; needs Ciro] | flags on; no label change | `preregistration.md` §5.2–5.3; `shells.md` T2.1 |
| OD-72 | **Timing order, clocks and temperature** (new; DT4, Task 1 P22; DT1 expectation, P19). Timed runs are interleaved in a seeded random order; clocks, temperature, power state, run index and order seed are recorded; a flag for clocks below 95% of the session maximum; no exclusions. The DT1 expectation for full-canvas Q2.3 (time set by the cap and k) is written before the runs, with an adjusted value beside G. | [proposed] | interleaved order; flags, no exclusions | `preregistration.md` §2.4; `shells.md` T2.2 |
| OD-74 | **Leading whitespace before the FLORES newline cut** (new; DT7, Task 1 P25): strip leading whitespace, then cut at the first newline. | [proposed] | as stated | `preregistration.md` §5.1; `results-schema.md` `out_text` |
| OD-15 | **Dream seeds (amended)**: {0, 1} for quality; the item score is the mean over seeds; seeds not resampled. Corpus metrics (FLORES chrF++, pooled broken-word rate) sum the per-sentence sufficient statistics of both seeds before the corpus statistic (Task 1 P17; Task 2 P12). The sum rule rests on a hypothesis about chrF++ scale invariance (sacrebleu 2.6.0 source not in the repo). | [proposed: spec-writer] (2 seeds decided) | as stated | `preregistration.md` §5; `results-schema.md` |
| OD-40 | **GPU-kernel-share bar** (Q2.6): 70%; labels passes / borderline / overhead-bound on the two-sided CI95 (by design: a measurement-validity bar, not a non-inferiority test; Task 1 P5). | [proposed] (`decisions/01` §6) | as stated | Q2.6 |
| OD-28 | Bootstrap p-value definition (two-sided, floored at 1/10,000); the label precedence is now one table (`preregistration.md` §2.2, Task 1 P1): Inside first, then Yes, Reverse, Inconclusive | [proposed: spec-writer; table decided by D2] | as stated | `preregistration.md` §2.2 |
| OD-62 | Q2.9: one primary contrast without Holm (m = 1); Dream items that overflow 2048 tokens excluded in both languages | [proposed: spec-writer] | as stated | Q2.9 |
| OD-24 | **Word definition**: `\p{L}+` runs; digits and punctuation are not words. Carried to point 2 in `decisions/01` §6 but not fixed in `decisions/02`. Also the E0 tokenization method (offsets; Dream via the Qwen2.5 fast tokenizer only if ids match) | [proposed: spec-writer] | as stated | `spec.md` §2.6, Q0.1 |
| OD-25 | Broken-word and grammar rates as pooled ratios (per-item mean as sensitivity); the human-labelled sheets split 50/50 into development (tune τ_Z) and test (gate) halves | [proposed: spec-writer] | as stated | `spec.md` §2.6, §11.3 |
| OD-54 | **Exclusion rules** beyond the decided EOS and newline cuts: truncated items kept; extraction failures scored 0; invalid and failed items excluded with counts; last word of truncated outputs and names/acronyms/digits excluded from broken-word counts; Dream context overflow excluded | [proposed: spec-writer] | as stated | `preregistration.md` §5 |
| OD-53 | **Q3b.2 outcome labels, ordered and exhaustive** (amended, Task 1 P13): "No (adjacency)" (with the note "placebo also differs" if applicable); "No (any boundary-like constraint)"; "Reverse"; "Yes (word identity matters beyond adjacency)"; "Inconclusive". The old labels could co-occur. | [proposed: spec-writer] | as in `shells.md` F3b.1 | Q3b.2 |
| OD-42 | Per-word matching check for Q3a.1: interpolate score vs words per forward per language; compare at English k = 4's words per forward | [proposed: spec-writer] | as stated | Q3a.1 |
| OD-41 | Q3a.1 secondary: DiD at k = 2, 8 and a slope on log₂ k (no decision value) | [proposed: spec-writer] | as stated | Q3a.1 |
| OD-43 | Exposure definition (≥ 2 pieces of a Spanish multi-token word committed in the same forward), pooled over the model's E3b guard benchmarks | [proposed: spec-writer] | as stated | Q3a.3 |
| OD-32 | "Large fertility difference within a pair" (Q0.1 caveat): tokens per word differ by more than 10% in either language | [proposed: spec-writer] | as stated | Q0.1 |
| OD-67 | Holm families per question (m values: Q2.1 6, Q2.2 2, Q2.3 6, Q2.8 2, Q3a.1/Q3a.2 5, Q3a.4 5, Q3b.1 4, Q3b.2 8, Q3b.3 4; tier-2 models separate). `decisions/02` decides "Holm over model × benchmark"; the family boundaries are my reading | [proposed: spec-writer] | as stated | `preregistration.md` §6 |

### 3.2 Planner definitions and names (may need an ADR; only a human creates ADRs)

The three naming items below are separate decisions. ADR-0001 (provisional) defines the count rules `top-k`, `threshold` and `factor`, and the grouping rules. Its own table says `top-k`: "LLaDA: k = L/N fijo" (fixed k = L/N; `vault/40-decisions/ADR-0001-planner-naming.md:36`). The code's `TopK` class uses a fixed k per step (`src/dllm_planners/decoding/planners/count.py:16`). The harness names `top-k-schedule` and `top-k-schedule-dream` (`count.py:58`, `count.py:164`) take `steps` and `n_masked` and follow a block schedule (the scheduled version). `TopK` (fixed k) and `top-k-schedule` can differ on ties (`count.py` docstring). Three names are in use for two count rules.

| ID | Item | Label | Default used |
|---|---|---|---|
| OD-81 | **Planner naming (new).** `top-k` (ADR-0001, scheduled, L/N per step) vs `TopK` (code, fixed k per step) vs `top-k-schedule` (harness, scheduled with steps). Plus the label `published-only` for published planners whose count rule is not mapped (EB-Sampler, DUS, PARD, SetCommit; Task 2 P20). Needs a human; an ADR only if a human agrees. | [open; needs Ciro; ADR only if agreed] | the names of `results-schema.md` row 25 (Task 2 P20) |
| OD-82 | **Ordering score as a third axis** (new; Task 3 P34, Task 2 P20). Count rule × grouping rule does not cover the order in which the scores rank the candidates (confidence, low-confidence, entropy, random). It is `planner_ordering_score`. Ciro decides whether it is a planner dimension or a control. | [open; needs Ciro] | separate column; not in the planner name | `results-schema.md` `planner_ordering_score` |
| OD-45 | **DUS applicability and the family mapping of DUS, SetCommit and PARD** (amended). DUS on Fast-dLLM v2 only if a CPU check shows applicability (sub-block 8). The grouping family of PARD is not verified: 2607.24306 §3 describes the leftmost accepted prefix under a confidence, margin or entropy threshold; the family is unverified per `AGENTS.md`. SetCommit has no measured grouping (its Fig. 3 is not broken words). Mapping stated only as "unverified" until a human checks. | [open check; needs Ciro for the mapping] | `published-only` for PARD, DUS and SetCommit | Q3a.4; `spec.md` §2.5 |
| OD-30 | **Names and definitions of the two new grouping controls**, today called "no-adjacent-pair" and "shifted-boundary placebo". They are not ADR-0001 names; `decisions/01` §5 says they need names agreed with Ciro. Proposed definitions: no-adjacent-pair skips any candidate adjacent to a position already chosen in the step; the placebo applies `one-per-word` to word starts shifted one token right | [pending names] / [proposed definitions] | as in `spec.md` §6.0 | `spec.md` §6.0 |
| OD-31 | **`random-paced` at fixed k = 4**: paced on `one-per-word`'s per-step count, drawn from `co-reveal`'s 4 candidates. ADR-0001 (provisional) defines it by `word-serial`'s pace, and `vault/50-maps/open-questions.md` lists its definition under threshold as open | [proposed: spec-writer] | as in `spec.md` §6.0 | `spec.md` §6.0 |
| OD-51 | **Word membership of masked positions** for the word rules (which word a masked candidate belongs to: e.g. the start-of-word marker of its argmax token). Part of the planner-interface PR (WP-A); start-of-word markers for LLaDA and Nemotron are unverified | open (shared contract) | none; must be fixed before E3b | `spec.md` §6 |
| OD-55 | Nemotron behaves like Fast-dLLM v2 as a block model for planner applicability | [agent's call] (`decisions/01` §5) | as decided-file text | `spec.md` §2.5 |

### 3.3 Models, decoding and protocol defaults

| ID | Item | Label | Default used |
|---|---|---|---|
| OD-90 | **LLaDA tokens per word: measured vs decided** (new; Task 5 P19). The project's measured LLaDA tokens per word (1.771 es, 1.073 en) differ from `decisions/04` §2 (1.92, 1.26). The Q0.1 table and the per-word comparisons depend on which is used. **Needs Ciro** (which value the spec cites; the measurement basis is in the paper-numbers file). | [open; needs Ciro] | the measured value, with the source named | `paper-numbers-check.md` row 33; `spec.md` §2.6; Q0.1 |
| OD-14 | Dream sampler top-k 50 (amended): in the `decisions/03` §2 table (unlabelled → [proposed]); it is the harness default (`DREAM_TOP_K`, the official sampler's implicit default); `vault/50-maps/open-questions.md` asks whether the authors meant it. The deviation log says the harness also applies it (Task 5 P24). **Needs Ciro**: keep top-k 50 (the harness default; unlabelled in `decisions/03`) or drop it. | [proposed; needs Ciro] | top-k 50 | `decisions/03` §2; `deviation-log.md` Part 1 |
| OD-18 | LLaDA EOS suppression on FLORES (amended): decided that the pilot decides; rule: the setting with fewer outputs shorter than 3 words; tie → off. Also: report the share of very short MMLU-ProX outputs with suppression off (see §5, A3). The LLaDA paper's "pure diffusion" setting (App. B.4, B.6) is the authors' scoring setting, not evidence of better results on our tasks (Task 5 P25). **Needs Ciro** to accept that reason in the deviation log | [proposed rule; needs Ciro (reason)] | as stated | Q2.1; `deviation-log.md` Part 1 |
| OD-16 | AR quality outputs come from the trace-mode loop (HF `generate` saves no outputs at the frozen commit); HF `generate` is used for timing | [proposed: spec-writer] | as stated | `spec.md` §9 |
| OD-64 | Check on 10 pilot items per language that the 7B/8B AR loop and HF `generate` give the same greedy outputs | [proposed: spec-writer] | in the pilot | `spec.md` §9 |
| OD-17 | One `QW-ar` run serves both Qwen pairs only if the rendered prompt ids (Fast-dLLM v2 vs Dream chat templates) are identical for every item (CPU check); otherwise two runs (amended: a union stop-set option is offered, not chosen; Task 2 P11). The union-stop run is a GPU run, deferred to the cut discussion | [proposed: spec-writer; union option needs Ciro] | two runs budgeted as the upper bound | `spec.md` §9; §4 X13 |
| OD-21 | IFEval: chat template on; cap 1280 for block and AR models (lm-eval default; not in the list confirmed in `decisions/04` §8) | [proposed] | as stated | `spec.md` §8 |
| OD-20 | FLORES prompt wording under the chat template (for example lm-eval's "English sentence: {src}\nSpanish sentence:" inside a user turn, or an instruction to translate) | [proposed: spec-writer] | lm-eval wording inside a user turn | `spec.md` §8 |
| OD-19 | MGSM 8-shot rendering: one user turn with the 8 native CoT exemplars, then the question | [proposed: spec-writer] | as stated | `spec.md` §8 |
| OD-22 | Q2.9 100-item subsample: drawn with a fixed seed from non-pilot MGSM items, same ids in es and en | [proposed: spec-writer] | as stated | Q2.9 |
| OD-23 | Q2.4: batch values 1, 2, 4, ... to OOM; MGSM-0 prompts; forced length 512; FLORES bucket at 128 only if budget allows; F2.3 forced lengths 128/256/512 (the F2.3 timing cost is OD-84) | [proposed: spec-writer] | as stated | Q2.4; F2.3 |
| OD-57 | An 80 GB GPU for the LLaDA and Dream batch sweeps beyond their L4 OOM batches (amended: Dream's sweep is decided, D1; its OOM batch is unknown, OD-85) | open (a larger GPU "can be requested") | not requested | §10; `shells.md` F2.2 |
| OD-85 | **Dream batch sweep: OOM batch and cost** (new; Task 3 P2). The sweep runs from B = 1 until out-of-memory (D1). Its OOM batch is unknown. Cost at the linear LLaDA rule: 4.2 h (B ≤ 4, in the base), 9.0 h (B ≤ 8), 18.7 h (B ≤ 16). Dream's canvas is 512 tokens for MGSM-0 prompts, within its 2048 limit | [proposed] | B ≤ 4 in the base (4.2 h) | Q2.4; §4 |
| OD-36 | LLaDA as the full-canvas family of Q2.4 | [agent's call] (`decisions/01` Q2.4) | LLaDA | Q2.4 |
| OD-27 | LLaDA optional block 32 + τ 0.9 point (E2 only, if budget allows) | [agent's call] (`decisions/03` §4) | not budgeted | `decisions/03` §4 |
| OD-26 | TPF content = content tokens / forwards up to the forward that committed the last content token; NFE in Q2.2 = total forwards (prefill, decode, commit) | [proposed: spec-writer] | as stated | `spec.md` §2.6 |
| OD-38 | Q2.5 estimate: Monte Carlo over random batches of batch-1 traces (per-sub-block maxima for Fast-dLLM v2; longest output for AR) | [proposed: spec-writer] | as stated | Q2.5 |
| OD-39 | Q2.6 profiling sample: MGSM-0, 20 items per language per path, plus one B > 1 point | [proposed: spec-writer] | as stated | Q2.6 |
| OD-76 | **Fast-dLLM v2 primary timing point** (new; Task 3 P10, Task 2 P24). Q2.3's primary timing point is `V2-t0.9` (sub-block cache off), since `V2-t0.9-sbc` has no quality run and its tokens per word, borrowed from `V2-t0.9`, is a hypothesis. The cache-on point is timed in Q2.4 and reported descriptively. This also fixes F2.1's single Fast-dLLM v2 point. | [proposed] | `V2-t0.9` (cache off) | Q2.3; F2.1; §2.1 |
| OD-77 | **Porting the Fast-dLLM v1 KV cache to LLaDA and Dream: out of scope** (new; `decisions/03` §2, unlabelled). Without it their timing is the uncached cost, approximate. **Needs Ciro** to confirm the label. | [proposed: `decisions/03` §2, unlabelled; needs Ciro] | out of scope | §16; `decisions/03` §2 |
| OD-12 | Pilot scope: E2 primary points and ARs on all four benchmarks plus `LL-k4`, `DR-k4`, `V2-k1`, `V2-k4`, `LL-k1` (for E3a variances) | [proposed: spec-writer] | as stated | `spec.md` §12 |
| OD-13 | Pilot stop rule: if MGSM accuracy at 2 tokens per step is below the Q2.1 floor for LLaDA or Dream, stop and ask a human | [proposed: spec-writer] | as stated | `spec.md` §12 |
| OD-46 | E3a-2 budget points, amended: 3 per planner; parameter values calibrated on pilot items (pooled es + en) to land near top-k k = 2, 4, 8 in forwards per word (calibration rule and target: OD-70); Fast-dLLM v2 threshold extra points τ = 0.7, 0.8. **LLaDA E3a-2 "if budget allows"** (`decisions/03` §1, unlabelled): 9 cells, about 53 h; **needs Ciro** to label it decided or cut it | [proposed: spec-writer (2–3 points decided); LLaDA part needs Ciro] | the 2–3 budget points; LLaDA E3a-2 not budgeted (cut X2) | `spec.md` §5 |
| OD-47 | E3a-2 benchmarks = the E3a set (MGSM, FLORES, + IFEval for block models) | [agent's call: spec-writer] | as stated (see cut X3) | `spec.md` §5 |
| OD-78 | **E3 tiers: Dream and Nemotron tier 2** (new; `decisions/03` §1, unlabelled). Tier 2 means: Dream and Nemotron enter E3 only after tier 1. **Needs Ciro** to confirm the label. | [proposed: `decisions/03` §1, unlabelled; needs Ciro] | tier 2 | `spec.md` §2.1, §5 |
| OD-79 | **Excluded models** (new; `decisions/03` §1, "Excluded" list): LLaDA-1.5, LLaDA2.x-mini, DiffusionGemma, DreamReasoner-8B, dParallel, SDAR 1.7B/4B, LLaDA-MoE [proposed]; SDAR-8B-Chat [decided]. **Needs Ciro** to confirm. | [proposed; needs Ciro] | excluded as listed | `spec.md` §2.1; `decisions/03` §1 |
| OD-80 | **Optional HF continuous-batching AR curve** in Q2.4, labelled "engine ceiling" (new; Task 3 P8 and its OD-74). Not costed. If run, it needs Ciro: it is an extra AR curve. It is optional and does not change any decided item. | [proposed, optional; needs Ciro if run] | not run | Q2.5; F2.7 |
| OD-50 | E3b English arms run with tier 2 (Q3b.3); F3b.1's English panel waits | [proposed: spec-writer] | as stated | Q3b.3 |
| OD-56 | MMLU-ProX fixed 300-item subsample for full-canvas models | [proposed] (`decisions/04` §3 B) | not adopted (cut X7) | `decisions/04` §3 |
| OD-66 | Bootstrap seed 0; greedy cells record seed 0 | [proposed: spec-writer] | as stated | — |

### 3.4 Team-level, process and code items

| ID | Item | Label | Default |
|---|---|---|---|
| OD-7 | **H-001:** whether its main contrast moves to Q3a.2 and Q3b.1 on standard benchmarks with an English control, and whether `datasets/es-handwritten-v1.jsonl` becomes exploratory | [pending] | not moved; `spec.md` §14 describes both |
| OD-5 | Priority order and "results that make later runs unnecessary". The order is approved before the pilot with the items of OD-69 | [agent's call] (`decisions/01` §6) | as in `spec.md` §12 |
| OD-6 | If Q3a.1 and Q3a.2 are both "No": run E3b as a generic anti-adjacency study, or drop it | [agent's call] says only that E3b loses its Spanish motivation | human decides then |
| OD-9 | Run quality-only grids on a faster GPU | [decided: open until pilot timings exist] | not used (cut X1) |
| OD-8 | Issue #13 dataset survey (literature comparability) | open team dependency | `spec.md` §15 states "no paper does X" claims as hypotheses |
| OD-58 | Path `results/<exp>/results.csv`; whether item-level rows are committed or kept under `runs/` (AGENTS.md forbids committing large data). Extended: `out_text` and `bw_detail` make the rows larger (Task 2 P8, P9, P27) | [proposed: spec-writer] | path as stated; commit policy open |
| OD-59 | Shell conventions (colors, footers) and the decision-label columns I added to T2.1 and T2.2 | [proposed: spec-writer] | as in `shells.md` |
| OD-60 | The Haiku translation ablation of issue #14 (translate the 250 English MGSM items with Haiku, compare with the human Spanish) is not in the decided design | open | not included; "saved Haiku translations" is therefore not applicable |
| OD-86 | **`bench.py plan` fallback charges threshold cells one forward per token** (new; Task 3 P36, flag). About 2.5 × the TPF cost model of §12. The hours printed by the bench will not match §12. A code issue for the pilot. | [flag; code issue] | §12 model; the bench is not used for the budget |
| OD-87 | **`grammar_binary_ok`: Spanish rule set not checked** (new; Task 2 §6). The ParallelBench grammar rules (Morris 2025 tool; LanguageTool categories) are not given in the paper; the Spanish category ids need a run of `language-tool-python` on pilot outputs. CPU only. | [proposed; developer check] | `grammar_binary_ok` is reported as secondary | `spec.md` §2.6; `results-schema.md` |
| OD-91 | **Claude run configuration in the deviation log** (new; Task 5 P23). Isolation of the Claude run was incomplete (project settings only: the global CLAUDE.md, the memory and the email still loaded), and the run had two attempts. **Needs Ciro**: which attempt is reported and how the row is worded. | [proposed; needs Ciro] | the row as corrected by Task 5 | `deviation-log.md` Part 1 |
| OD-92 | **Dataset `source` field** (new; Task 5 X16). `datasets/es-handwritten-v1.jsonl` says `source: hand-written`; the author is Claude Code (`author: claude-code-draft`), as `datasets/README.md` says. The field is misleading. | [proposed; data fix] | relabel the field | `datasets/README.md`; H-001 (OD-7) |
| OD-93 | **Columns the phase-2 schema needs** (new). Task 1 asks for columns that Task 2 does not define: `run_index`, `order_seed`, `mem_clock_mhz`, `power_state`, `words_pre_eos` (the EOS share is `truncation share past EOS`, derived). Task 2 has `timing_order` and `gpu_sm_clock_mhz` for the same purposes. Also: the planning verdict is computed by the script from the CSV (not stored), and the decision labels are derived, not columns. Task 2 decides which of these become columns; `results-schema.md` needs one human review (OD-65). | [open; schema decision] | Task 2 §4 names; derived labels | `results-schema.md`; `shells.md` |

## 4. Budget cut options

Every hour figure is a hypothesis from the cost model in `spec.md` §12 (reconstructed in Task 3 §3). The base tier-1 total is 721 h; the range with optional items is 729–774 h (OD-1). The pilot remeasures; `bench.py plan` recomputes (its fallback is wrong, OD-86). "Changes a decided item" means the cut needs Ciro's explicit decision. These options are illustrations for the cut discussion after the spec is final, not recommendations, and no run is added by this list.

**D1 cost.** The Dream batch sweep (D1) adds 4.2 h to the base (B ≤ 4, linear rule), 9.0 h at B ≤ 8 and 18.7 h at B ≤ 16. Its OOM batch is unknown (OD-85). Dream's sweep is timing with seed 0, so it is not affected by a Dream-seed cut (X6).

**Items outside the base.** F2.3 forced-length timing (OD-84): about 19 h at 100 items per language, about 10 h at 50, not in the 721 h base. The E3a-2 calibration to the 0.292 target (OD-70) saves about 16 h (V2 143.4 h + LLaDA 48.6 h instead of 208.1 h).

**Largest single uncertainty.** The Fast-dLLM v2 per-forward constant drives about 36.5% of the base (263.5 h of 721.4 h). At 0.098 s per forward it gives 604.5 h (−117 h); the constant looks implausible against LLaDA's [hypothesis]. Dream constants ×0.75 → 681 h, ×1.25 → 762 h; LLaDA constants ×0.75 → 686 h, ×1.25 → 757 h.

| ID | Cut | L4-hours saved [hypothesis] | Changes a decided item? | Consequence per question |
|---|---|---|---|---|
| X1 | Run quality-only grids (E2 quality, E3a, E3b) on a faster GPU | moves up to about 550 (not recomputed by Task 3) of the 729–774 h off the L4 budget; their cost on the other GPU, in credits, is unknown | no (decided: open until pilot timings exist) | Design unchanged. All cells of one contrast must run on the same GPU type; timing stays on one L4; bf16 numerics may change greedy outputs vs the L4 [hypothesis]; `gpu_name` recorded per row. Q2.2 forward counts do not depend on GPU speed [hypothesis]. |
| X2 | No E3a-2 on LLaDA ("if budget allows" in `decisions/03` §1; OD-46) | 53 | no (its status is unlabelled; OD-46) | Q3a.4, Q3a.5 answered for the block family only. |
| X3 | E3a-2 on Fast-dLLM v2 without IFEval | 103 (not recomputed) | no (benchmark set is my agent's call, OD-47) | Q3a.4, Q3a.5 decided on FLORES (MGSM cannot decide anyway); no IFEval frontier. |
| X4 | E3a-2 at 2 budget points instead of 3 | 44 on Fast-dLLM v2 (15 without IFEval), 18 on LLaDA (not recomputed) | no (2–3 decided) | Coarser curves; more planners "not reached" at a cost level in Q3a.4/Q3a.5. |
| X5 | k = 1 only on a fixed 100-item subsample per language (`decisions/01` cut option, not decided) | 26 (Fast-dLLM v2) + 12 (LLaDA); ≈ 25 more for Dream in tier 2 (not recomputed) | keeps k = 1 (decided) but on fewer items | Q3a.1 **cannot decide** at n = 100 on any benchmark (MGSM 13–22 pp, FLORES 2.7–5.1 chrF++, IFEval 13–22 pp with Holm); Q3a.2 cannot decide (1.0–3.4 per 100 words); T3a.2 "fraction of k = 1" columns rest on 100 items. |
| X6 | Dream with one seed instead of two for quality | 65 in E2 (45 of it MMLU-ProX); 30 in E3a tier 2 (not recomputed) | **yes** (2 seeds decided) | Q2.1/Q2.3 for the Dream pair lose the seed average; sampling noise enters each item score once. The Dream batch sweep (timing, seed 0) is unaffected. |
| X7 | MMLU-ProX on a fixed 300-item subsample per language for LLaDA and Dream (`decisions/04` §3 B, proposed) | 16 (LLaDA) + 44 (Dream, 2 seeds) (not recomputed) | no | Q2.1 MMLU-ProX for those pairs: SDE 7.8–13.0 pp (cannot decide; it already cannot at 588 with Holm). Changes the Q2.1 pairing set per pair. |
| X8 | Dream in E2 at its primary point only (drop k = 4) | 43 (not recomputed) | **yes** (two points decided) | F2.1's Dream line becomes a point; Q2.3 for Dream at one point; the Dream sweep already runs at k = 2 (`DR-k2`); Dream's E3a (tier 2) would need k = 4 later. |
| X9 | Q2.4 forced length 256 instead of 512 | ≈ 11 (not recomputed) | no (proposed) | Forced length below the 320 tokens that the serving paper associates with understated variance; F2.2 at a shorter output. |
| X10 | Q2.3 timing on 100-item subsamples instead of all MGSM and FLORES items | **37** (Task 3: Q2.3 total 80.0 h, minus 43.0 h remaining); **43 h remain** | no (proposed) | Q2.3 **cannot decide** (SDE 11–23% > 10%); F2.1 and T2.2 still drawn. |
| X11 | Single pass for quality and timing: run E2 cells that need no per-step trace (`LL-k2`, `DR-k2`, `DR-k4`, AR cells) once, in timing mode with outputs saved, after timing mode passes its invariance test | ≈ 40–60 (not recomputed; Q2.3 batch-1 runs reuse the quality runs) | no | E2 quality waits for timing mode (WP-F); all those runs need an exclusive L4; per-step traces (and exposure) are missing for those cells, which no question needs (exposure uses k = 4 and τ = 0.9 cells; `LL-k4` keeps its trace). |
| X12 | Drop Llama-3-8B IFEval | 8 | **yes** (`decisions/04` A(c): AR models run IFEval) | No decision affected (LLaDA has no IFEval); a descriptive AR number is lost. |
| X13 | One Qwen2.5-7B AR run for both pairs (if the CPU id check passes, OD-17) | 18 | no | None. |
| X14 | Do not hold out the pilot (its outputs become part of the main grid). **Available only before the pilot starts**; after it, it is a deviation (`preregistration.md` §9) | ≈ 25 (pilot cells reused) | no (proposed) | n stays full (better SDEs); the pilot variance estimate is then computed on items that are also analyzed, which is acceptable because δ is fixed and the pilot sets no threshold [hypothesis]. |
| X15 | Defer E3b English arms (tier 2) | 29 (not recomputed) | no | Q3b.3 and F3b.1's English panel wait (already the default). |
| X16 | Skip the Nemotron gate | ≈ 105 (not recomputed) | no (gated) | Q2.8 dropped; no same-weights paradigm contrast. |
| X17 | Do not run the optional `LL-b32-t0.9` point | 24 (not recomputed) | no | No literature-comparable fast LLaDA point (already the default). |
| X18 | No MMLU-ProX for full-canvas models at all | 32 (LLaDA) + 89 (Dream) (not recomputed) | **yes** (decided benchmark) | Q2.1 for the LLaDA and Dream pairs on FLORES only; the Holm family shrinks, which helps FLORES. |
| X19 | E2 timing on a reduced set of models (for example Fast-dLLM v2 and LLaDA pairs only for Q2.3) | ≈ 30 + the Dream sweep (4.2 h at B ≤ 4) | **yes** (Q2.3 pairs and the D1 sweep decided) | Dream (and Nemotron) Q2.3 rows not run; Dream's batch sweep not run (D1 reversed). |

**Scale of the cut needed (illustration, not a recommendation).** Without X1, reaching about 270 hours from the 729–774 h range needs roughly X2 + X3 + X5 + X7 + X10 + X13 + X14 (≈ 350 hours, none changing a decided item; the X2, X3, X5, X7 and X13 figures are not recomputed by Task 3) plus about 100 hours more, which requires cuts that change decided items (for example X6, X12, X18). With those cuts, Q2.3, Q3a.1 and Q3a.2 lose their ability to decide (X5, X10). X1 alone may make the decided design fit if the faster GPU's credit cost allows; that is unknown.

## 5. Arguments about decided items (kept unchanged in the spec)

| # | Decided item | Argument | What a human could consider |
|---|---|---|---|
| A1 | Q2.1 primary outcomes MMLU-ProX and FLORES, Holm over pair × benchmark (m = 6) | Under the assumed variance, MMLU-ProX at n = 588 cannot decide (SDE 5.6–9.3 pp with Holm > δ = 5 pp); only FLORES can | Accept "cannot decide" for MMLU-ProX; or decide whether the Holm family is per benchmark; the pilot may change the verdict |
| A2 | MGSM as an E3a benchmark | MGSM cannot decide any accuracy contrast at n = 250 (Q3a.1 8.4–14.0 pp, Q3a.4 6.8–10.8 pp, Q3a.5 5.6–8.9 pp); E3a's accuracy decisions rest on FLORES | Keep MGSM for broken words and for comparability with GSM8K papers; read its accuracy rows as descriptive |
| A3 | LLaDA EOS suppression off for MMLU-ProX | MMLU-ProX here is 0-shot CoT with a 512-token canvas, not plain multiple choice; the LLaDA paper says pure diffusion without suppression gives "extremely short generations" (App. B.4) | Check the share of very short outputs in the pilot before the main run; see OD-18 on the reason |
| A4 | Llama-3-8B-Instruct (not 3.1) as LLaDA's partner | Its card states English as the intended use; a Spanish-weak AR could make LLaDA's es-en gap look smaller and confound Q2.1 and Q2.3 for that pair [hypothesis] | Keep, with the caveat; or add Llama-3.1 later as a sensitivity row (16 GB download, gated) |
| A5 | IFEval on AR models, including Llama-3 | Llama-3's IFEval has no paired dLLM (LLaDA does not run IFEval); it costs about 8 L4-hours for a descriptive number | Cut X12 |
| A6 | Dream with 2 seeds at 2 and 4 tokens per step on MMLU-ProX | Dream is the most expensive model (≈ 129 h of E2 quality, 89 h of it MMLU-ProX); its batch sweep (D1) adds 4.2 h | Cuts X6, X7, X8 |
| A7 | k = 1 in the E3a sweep on all items | It is about 53% of a full-canvas sweep's forwards, but Q3a.1 and Q3a.2 cannot decide if it is subsampled to 100 items | Keep as decided, cut elsewhere |
| A8 | Q2.3 on every speed point of every pair | Deciding Q2.3 needs full-n timing (FLORES all sentences); that is ≈ 80 hours (Task 3) | Cut X10 or X11 |
| A9 | One primary outcome per question | Q2.3 asks two things (speedup, and its language interaction); part (i) now has its own family (OD-68) | OD-35 picks the interaction as primary; OD-68 decides whether part (i) is a decision |

## 6. What I could not complete, and limits of this run

- **No timing exists.** Every hour figure rests on one unlinked 37 s figure and extrapolations (`bench/plan.py`); the AR constants are the Task 3 reconstruction (its §3), which reproduces the table's own figures, but not the constants.
- **Variance is assumed.** Every provisional SDE uses assumed SDs; none is measured.
- **Costs not recomputed:** only the rows named in §4 were recomputed (Task 3). X1, X3–X5, X7, X9, X11, X13 and their subsamples are the figures of the one-shot spec.
- **Second-hand facts not verified:** everything from papers not in the folder (CaRE 2607.24763, LCB 2406.20052, GSM1k 2405.00332, MGSM 2210.03057, MMLU-ProX 2503.10497, McHugh 2012), from model cards, from `EVAL.md` / `eval.sh` / issue #56, and from the HF API (dataset revisions). They are rows marked "no" in `paper-numbers-check.md`.
- **Nemotron Table 5:** the column attribution of the AR vs diffusion averages is unclear from the PDF text (`paper-numbers-check.md` C1); Task 5 confirmed the rendered values (AR mode 63.61 at TPF 1.00; diffusion 63.18 at TPF 2.57) but not the attribution of the averages.
- **LLaDA Table 8:** values present, layout garbled; checked on a rendered page by Task 5 (C2 adds the block-32 vs pure-diffusion contrast); not used for a number.
- **Harness facts:** I re-read only the lines listed in `paper-numbers-check.md` row 58; the rest of `spec.md` §10 is the readiness audit's (agent, line numbers approximate).
- **"No paper does X" statements** rest on keyword searches (mine: "spanish" over 84 PDFs) and on agents' non-systematic searches.
- **Exact versions** of numpy, wordfreq and the approved new dependencies are "to pin"; I did not read `uv.lock`.
- **FLORES+ splits and sizes** are unknown until access is granted; the 1012 devtest size is from the agent note and the benchmarks note.
- **I did not run** any project script, test, model or GPU job, and wrote nothing outside `specs/comparison_experiment/spec-claude/` (the one-shot) and the phase-1 proposals folder; the human steps that edit the vault (H11, H14) are not done.
````
