# Applied changes: Task 5 (`spec-final/paper-numbers-check.md`, `spec-final/deviation-log.md`)

Phase 2, applied 2026-11-02 after Ciro's approval. Only the two files above were edited. Nothing committed. Proposal numbers (P#) refer to `task5-numbers-and-deviations.md`. Ciro's item numbers refer to `01-ciro-decisions.md`. Columns R3 and re-check in the paper-numbers file are agent checks, not human checks.

| date | item | change | reason (review ID / proposal #) | approved by |
|---|---|---|---|---|
| 2026-11-02 | paper-numbers-check §1 table, header and separator | Added two agent-check columns: "R3 reviewer check (agent, not human)" and "Re-check, 2026-11-02 (agent, not human)"; "Read in source" values updated per row | review §4; P21, P15–P17 | Ciro, 2026-11-02 |
| 2026-11-02 | paper-numbers-check intro block | Added a note that the agent-check columns are not human checks | P21 | Ciro, 2026-11-02 |
| 2026-11-02 | paper-numbers-check rows 1–4, 6, 7, 10, 14–16 | Read-in-source values and locations refreshed; row 7 now cites App. A.4 heading and list | review §4; P15 | Ciro, 2026-11-02 |
| 2026-11-02 | row 5 (Peng et al.) | "e.g." hedge kept; §5.3.2 location; Peng's pair is Fast-dLLM v2-7B vs LLaMA3.1-8B-Instruct, not our pair | R3 row 5; P9 | Ciro, 2026-11-02 |
| 2026-11-02 | row 8 (Fast-dLLM v2 τ = 0.9) | Model size behind Fig. 4 noted as not stated | P13 | Ciro, 2026-11-02 |
| 2026-11-02 | row 9 (Fig. 4 labels) | Labels placed on the accuracy curve, no unit in the caption; "tokens per forward" marked as hypothesis | R3 row 9 (narrowed, not rejected); P10 | Ciro, 2026-11-02 |
| 2026-11-02 | row 11 (EOS suppression) | Zero-EOS list from App. B.4 and B.6 (includes HumanEval); `logits_eos_inf` marked as EVAL.md only | review §4 (C3); P14 | Ciro, 2026-11-02 |
| 2026-11-02 | row 12 (Fast-dLLM threshold, Table 4) | Source named as Jazbec et al. (2512.09106); checked on the rendered table | R3 (Jazbec Table 4); P12 | Ciro, 2026-11-02 |
| 2026-11-02 | row 13 (Fayyaz et al.) | English is only the source in the 25-language run; English output in WMT23 de→en | R3 row 13; P4 | Ciro, 2026-11-02 |
| 2026-11-02 | row 33 (LLaDA tokens per word) | Planning values (1.92 es, 1.26 en; `decisions/04` §2) and the reported values (1.771 es, 1.073 en, ref-main-idea §2.2 Table 1, not re-measured) are labelled as different methods; the two disagree; Q0.1 re-measures; cites OD-90 | P19; item 16 | Ciro, 2026-11-02 |
| 2026-11-02 | row 38 (dInfer) | 10× is algorithmic and system changes together; not systems alone | R3 row 38; P2 | Ciro, 2026-11-02 |
| 2026-11-02 | row 39 (Uno) | Quotes replace "must beat a speculative AR" | R3 row 39; P3 | Ciro, 2026-11-02 |
| 2026-11-02 | row 40 (Kim et al.) | Plateau near batch 8 for block-wise LLaDA with dual cache at prompt length 128; setting stated | R3 row 40; P5 | Ciro, 2026-11-02 |
| 2026-11-02 | row 41 (LLaDA mentions) | 73 of 84 PDFs (69 exact string); keyword counts, not citations | R3 row 41; P1 | Ciro, 2026-11-02 |
| 2026-11-02 | row 45 (adjacency; SetCommit) | Spacing and GSM8K accuracy, not broken words; numbers from Table 11 and Fig. 3 | R3 row 45; P6 | Ciro, 2026-11-02 |
| 2026-11-02 | row 46 (random vs confidence) | ParallelBench result in §6; ordering axis, not grouping; 2608.25505 §6.1–6.3 added | R3 row 46; P7 | Ciro, 2026-11-02 |
| 2026-11-02 | row 48 (post-training; Nemo-FT) | Nemo-FT results published in Table 1; checkpoint not stated; Dream and LLaDA details checked | review §4; P18 | Ciro, 2026-11-02 |
| 2026-11-02 | row 49 (Entropy-Valley; "no paper") | Reveal-order diagnostic on EnZh; "only" marked as search result | R3 row 49; P8 | Ciro, 2026-11-02 |
| 2026-11-02 | rows 16–37, 42–61 | Verdicts in the agent columns; caveats on rows 43, 50–54 (keyword-level or search-level) | review §4; P16, P17 | Ciro, 2026-11-02 |
| 2026-11-02 | C1 (Nemotron Table 5) | Rendered Table 5 confirms AR 63.61 (TPF 1.00) and diffusion 63.18 (TPF 2.57); location updated | R3 C1; P11 | Ciro, 2026-11-02 |
| 2026-11-02 | C2 (LLaDA Table 8) | Table 8 values and caption confirmed; block 32 beats pure diffusion on GSM8K and Math | review §4 (C2); P14, P20 | Ciro, 2026-11-02 |
| 2026-11-02 | C3, C4, C5 | Confirmed against text; agent columns filled | review §4; P20 | Ciro, 2026-11-02 |
| 2026-11-02 | paper-numbers-check §2 table | Two agent-check columns added; C1–C5 values filled | P21 | Ciro, 2026-11-02 |
| 2026-11-02 | paper-numbers-check rows 62–73 (new) | Added: 49.1% vs 5.4% (reported, ref-main-idea, not re-measured); FLORES 1012/997; lm-eval names and FLORES prompt; "~200 prompts"; "50 prompts" by Claude Code; weight sizes; Llama-3.1 ~16 GB; Dream `<|mask|>` error; variance draft (upper MDE ends do not reproduce); planner applicability and exclusions; PARD rule | review §3.5 and R1; P22; item 16 (row 62) | Ciro, 2026-11-02 |
| 2026-11-02 | paper-numbers-check, spec-facing text | Proposal-internal references (X#, P#) removed from the spec text; "spec wording to align" used where a spec.md statement must change | editorial; P22 cross-references | Ciro, 2026-11-02 |
| 2026-11-02 | deviation-log, Revision log section (new, before Part 1) | Empty section with header and columns date / item / change / reason (review ID) / approved by; orchestrator fills rows | brief (phase 2); P28 | Ciro, 2026-11-02 |
| 2026-11-02 | deviation-log Part 1, Claude run configuration | Isolation was incomplete (global CLAUDE.md, memory index, org block, email still loaded); two attempts recorded; reasons marked partly met; tracked as OD-91 | review §3.1; P23; item 17 | Ciro, 2026-11-02 |
| 2026-11-02 | deviation-log Part 1, Dream decoding | Harness also applies top-k 50 (labelled harness default; open as OD-14) | P24; item 17 | Ciro, 2026-11-02 |
| 2026-11-02 | deviation-log Part 1, LLaDA canvas and EOS | Reason now cites Table 8 (block 32 higher on GSM8K and Math; pure higher on five others); decision unchanged; FLORES decided by pilot (OD-18) | P25; item 17 | Ciro, 2026-11-02 |
| 2026-11-02 | deviation-log Part 1, operating points | LLaDA one-token-per-step source is App. B.6 (read in the PDF); Dream recipe marked as reported by agent | P26 | Ciro, 2026-11-02 |
| 2026-11-02 | deviation-log Part 1, AR partner (Llama-3) | ~16 GB download marked as reported by agent, not checked | P27 | Ciro, 2026-11-02 |
| 2026-11-02 | deviation-log Part 1 rows 9, 10, 11, 15, 17, 18; Part 2 | No change (read correctly against the decisions); Part 2 stays empty | P29 | Ciro, 2026-11-02 |

Checks run after applying: every quoted old block of the proposal (20 for the paper-numbers file, 4 full rows for the deviation log, plus the Llama-3.1 phrase) is absent from the edited files; every table row of `paper-numbers-check.md` has 9 cells in §1 and 8 in §2; no "Task N", "X#", "P#" or "DT#" references remain; the LLaDA tokens-per-word values appear only with the "reported" label.

Flagged to the coordinator (not edited, other tasks' files): `task4-shells-and-open-decisions.md` OD-90 (Appendix B, line 966) and its §3.3 text (line 419) still say "measured" for 1.771 and 1.073. `decisions/04` §2 erratum: written by the orchestrator, as item 16 says.

## Re-review fixes (`02-re-review-fixes.md`, Task 5 section and shared definitions)

| date | item | change | reason (review ID / proposal #) | approved by |
|---|---|---|---|---|
| 2026-11-02 | `deviation-log.md` revision log, rows for `preregistration.md`, `spec.md` and `shells.md`/`open-decisions.md` Item 7 (Q3a.4 α at 0.025 / 5) | Marked "Superseded by the 0.025 / (K − 1) row (`preregistration.md`: Q3a.4 α)"; reasons restated in the shared reference format | re-review Task 5 item 1; shared definitions (Q3a.4 α) | Ciro, 2026-11-02 |
| 2026-11-02 | `deviation-log.md` revision log, row `preregistration.md`: Q3a.4 α: Bonferroni over the comparisons actually made | Approval relabelled "[orchestrator's reading of Ciro's item 7 (Bonferroni across the comparisons with the top planner); confirmation pending]". LLaDA K − 1 corrected to 3 under the shared K table (K = 4); the row's SDE coefficient 3.339 was computed with K − 1 = 4 and is marked pending recomputation | re-review Task 5 item 1; shared definitions (K table) | [orchestrator's reading of Ciro's item 7 (Bonferroni across the comparisons with the top planner); confirmation pending] |
| 2026-11-02 | `deviation-log.md` revision log, row `spec.md`, `shells.md`, `open-decisions.md`: Q3a.4 α | Approval relabelled with the same label; LLaDA K − 1 = 3 (shared K table); SDE coefficient pending recomputation | re-review Task 5 item 1; shared definitions | [orchestrator's reading of Ciro's item 7 (Bonferroni across the comparisons with the top planner); confirmation pending] |
| 2026-11-02 | `deviation-log.md` revision log, row `shells.md`/`open-decisions.md`: Item 1 (OD-69, OD-10, OD-5) | OD-5 is not defined in `open-decisions.md`; marked "OD-5 (retired; it was in spec-claude)" | re-review Task 5 item 2 (OD-5 rule) | Ciro, 2026-11-02 |
| 2026-11-02 | `paper-numbers-check.md` row C2 (LLaDA Table 8) and `deviation-log.md` Part 1 LLaDA canvas row and revision-log rows for C2 and the LLaDA canvas | Table 8 Math 42.2 restated: the block-32 row prints 42.2 under Math (checked by column alignment on the rendered page, p. 24); Sec. 3 of the paper pairs 42.2 with GSM8K 78.6, which App. B.4 places at block length 8; the Math block length is therefore not confirmable from the text. Wording "block 32 beats pure diffusion on Math" removed | re-review Task 5 item 3 | Ciro, 2026-11-02 |
| 2026-11-02 | `paper-numbers-check.md` row 73 (PARD), R3 cell | "R3 item 3.4: §3" replaced by "R3: PARD mapping does not hold (review §3.5)"; intro note now states that R3 is the evidence reviewer | shared definitions (reference format) | Ciro, 2026-11-02 |
| 2026-11-02 | `deviation-log.md` revision log, row for `paper-numbers-check.md` rows 62–73 | The `<|mask|>` text escaped so the table row has five cells | formatting (table integrity) | Ciro, 2026-11-02 |
| 2026-11-02 | `deviation-log.md`, all bare "item N" and "00-decisions item N" references (90 in total) | Converted to "Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item N)" | shared definitions (decision references) | Ciro, 2026-11-02 |

Shared definitions checked and not applicable to these two files: the freeze SHA (no SHA stated), F2.3 (19.5 h; no hour figure in these files), LLaDA E3a-2 status (no mention), Q3b.1 labels (no guard label in these files).

Not done in these two files, for the orchestrator: the revision-log rows the orchestrator wrote still contain proposal-internal references (about 200 "P#" references, about 40 "Task N P#", about 30 "R# M#" or "R3" numbers, 12 "E#" numbers and 7 "advisor N" references). They cannot be mapped to review sections without the orchestrator's own mapping; they are not removed here.

Flagged for other owners: `decisions/03` line 98 states Math 42.2 as "block 32" (orchestrator: same caveat applies; the block length of 42.2 is not confirmable from the text). `task4-shells-and-open-decisions.md` OD-90 (Appendix B) still says "measured" for 1.771 and 1.073 (flagged before; re-check).
