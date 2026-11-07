# Applied changes: Task 3 (`spec-final/spec.md`)

Applied in phase 2 to `spec-final/spec.md` only. Numbers are the final OD numbers from Task 4 §1.1. The LLaDA tokens-per-word values are reported (`ref-main-idea` §2.2, Table 1), not measured by this project.

| date | item | change | reason (review ID / proposal #) | approved by |
|---|---|---|---|---|
| 2026-11-02 | header L9 | Conflicts line: the Dream batch-sweep conflict resolved (D1); no `CONFLICT-n` open | D1; P1 | Ciro, 2026-11-02 |
| 2026-11-02 | H10 | Confirm near-conflict reading; the Dream conflict is resolved | D1; P1 | Ciro, 2026-11-02 |
| 2026-11-02 | Q2.3 pairs | Dream batch 1 here; its sweep is Q2.4 (old "batch 1 only" corrected) | D1; P1 | Ciro, 2026-11-02 |
| 2026-11-02 | §2.4, Q2.4, §2.1 DR row, §9, §12.3 item 6 | Dream batch sweep in Q2.4 (three pairs); Dream canvas as forced length; Dream OOM batch open (OD-85) | D1; P2 | Ciro, 2026-11-02 |
| 2026-11-02 | Q2.7 | dInfer restated as `decisions/01` (algorithmic and system changes together; LLaDA-MoE, 8×H800); Uno quote and EAGLE-3/DFlash baselines | D6; errata; P3 | Ciro, 2026-11-02 |
| 2026-11-02 | §2.5, E3a-2 | PARD is the leftmost accepted prefix under a threshold (2607.24306 §3); "PARD k" becomes "PARD threshold"; PARD and DUS `published-only` | errata (PARD); P4; item 21 | Ciro, 2026-11-02 |
| 2026-11-02 | Q2.2 "Why" | Fayyaz: English is the source language in the 25-language run (Fig. D.1); English output elsewhere (WMT23) | errata (Fayyaz); P5 | Ciro, 2026-11-02 |
| 2026-11-02 | Q2.4 justification | LLaDA "most-cited": 73 of 84 PDFs (case-insensitive), 69 (exact case), measured | errata (LLaDA count); P6 | Ciro, 2026-11-02 |
| 2026-11-02 | §17 | Three new risk rows: faster-GPU numerics; chat template incl. Qwen default system prompt; step budget. Nemotron row restated (see below) | R1 M1; P7 | Ciro, 2026-11-02 |
| 2026-11-02 | §2.1 labels | LLaDA E3a-2 "if budget allows" [proposed; deferred to the cut discussion; OD-46] | item 18 (a); R1 M5; P8 | Ciro, 2026-11-02 |
| 2026-11-02 | §2.1 | v1 KV-cache port out of scope [decided; OD-77] | item 18 (b); R1 M5; P8 | Ciro, 2026-11-02 |
| 2026-11-02 | §2.1 | Dream and Nemotron tier 2 for E3 [decided; OD-78]; excluded-model list added [decided; OD-79] | item 18 (c), (d); R1 M5; P8 | Ciro, 2026-11-02 |
| 2026-11-02 | Q2.5 | Continuous-batching AR curve: optional, deferred to the cut discussion [proposed; OD-80] | item 18 (e), item 22; R1 M5; P8 | Ciro, 2026-11-02 |
| 2026-11-02 | Q2.3 Cells and §9 | Dream timed with seed 0; code argument; "one seed is enough for wall-clock time" stated as a hypothesis [decided; OD-34] | item 10; R1 minor; P9 | Ciro, 2026-11-02 |
| 2026-11-02 | Q2.3 Cells | Fast-dLLM v2 primary timing point `V2-t0.9` (sub-block cache off), sourced to 2509.26328 §4.3 and Fig. 6a [proposed; OD-76] | R1 minor; P10 | Ciro, 2026-11-02 |
| 2026-11-02 | §2.1 LL-k row | LLaDA cell name `LL-k`; harness count rule `top-k-schedule` (naming clash in OD-81) | R1 minor; P11 | Ciro, 2026-11-02 |
| 2026-11-02 | §12.2 | F2.3 forced-length timing added to the cost table at 100 items per language (≈ 19 h); listed among cut options [OD-84] | item 11; R1 minor; P12 | Ciro, 2026-11-02 |
| 2026-11-02 | §12.1 | Cost assumptions A1–A8 renamed CM1–CM8 (the A-series clashes with open-decisions §5) | R1 minor; P13 | Ciro, 2026-11-02 |
| 2026-11-02 | §2.7, §2.8 | "≤" removed; margin written as δ_log = log 1.10 = 0.0953; boundary convention in `preregistration.md` §1 | R1 minor; P14; Task 1 P30 | Ciro, 2026-11-02 |
| 2026-11-02 | §2.8, Q3b.1 | Guard reach one-sided and unadjusted: MGSM 3.5–6.1 pp (depends), IFEval 2.4–4.1 pp (can decide), FLORES 0.23–0.47 chrF++ (can decide) [OD-52] | item 6; R2 SDE; P15 | Ciro, 2026-11-02 |
| 2026-11-02 | §2.8 | Q2.3 FLORES at n−50: 3.4–7.0%; Q2.4 with t(18): 2.7–6.9%; Q2.8 sensitivity at ρ = 0 (cannot decide) | R2 SDE; P16 | Ciro, 2026-11-02 |
| 2026-11-02 | §2.8, Q3b.3 | ρ = 0.3–0.5 is the main planning value (SDE 0.42–1.00 / 0.29–0.68 / 0.42–0.99); ρ = 0 is the sensitivity; verdict stated per ρ [OD-75] | item 9; R2 ρ; P17 | Ciro, 2026-11-02 |
| 2026-11-02 | §0, §12.2 | Cost totals recomputed with F2.3 (≈19 h), Q2.3 ≈ 80, Q2.4 ≈ 27 (with Dream), E2 timing ≈ 159, E3a-2 at 0.292 (143 + 49 = 192); base 725, 733 with the +8, 778 at the upper end | item 2, item 11; R2 cost; P18 | Ciro, 2026-11-02 |
| 2026-11-02 | §12.2 cut options | X10 saving ≈ 37 h (not ≈ 50), recorded in the cut discussion; deferred items listed (no new runs) | item 22; R2 cost; P18 | Ciro, 2026-11-02 |
| 2026-11-02 | §12.1 CM7 | E3a-2 cost target 0.292 (mean 1/k, k = 2, 4, 8); the grid values stay open until before the pilot (OD-70, closest in log space, ties to the smaller) | item 2; P19 | Ciro, 2026-11-02 |
| 2026-11-02 | §5 E3a-2 | Calibration target 0.292 and the grid rule (OD-70) | item 2; P19 | Ciro, 2026-11-02 |
| 2026-11-02 | §12.1 | Sensitivity paragraph (V2 at 0.098 → 611 h; LLaDA ±25% → 689/760 h; Dream ±25% → 683/767 h; Dream sweep B ≤ 8/16 → 730/739 h; F2.3 at 50 → 715 h) and the `bench plan` upper-bound note (OD-86) | R2 cost; N2; P19, P36 | Ciro, 2026-11-02 |
| 2026-11-02 | §2.2 pilot split | Pilot items held out from the main analysis; main-analysis n = n − 50 [OD-10] | item 1 | Ciro, 2026-11-02 |
| 2026-11-02 | §12.3 heading | Priority order approved (decided) | item 1 | Ciro, 2026-11-02 |
| 2026-11-02 | §11.4 | Freeze by commit SHA before the pilot, with gate thresholds (OD-10, OD-33, OD-40, OD-44; freeze bundle OD-69) | D5; P22 | Ciro, 2026-11-02 |
| 2026-11-02 | §2.8 rules 5 and 6; §2.8 verdict sentence | Planning labels never override an observed result (D2); δ and gate thresholds frozen before the pilot | D2, D5; P21, P22 | Ciro, 2026-11-02 |
| 2026-11-02 | §2.7 | Outcome labels summarised: Yes, No, Reverse, Inconclusive; "No (effect below δ)"; Holm-TOST sensitivity; pointer to `preregistration.md` §2.2 | D2; P21; Task 1 P1 | Ciro, 2026-11-02 |
| 2026-11-02 | Q2.1 gate | Floor gate on point estimates, main-run items; MMLU-ProX chance clause deleted [OD-33] | item 4; P10 (Task 1) | Ciro, 2026-11-02 |
| 2026-11-02 | Q3a.3 rule | Exposure gate zone default: E3b runs unless the upper 95% bound at k = 4 is below 10% [OD-44] | item 3; D5; P22 | Ciro, 2026-11-02 |
| 2026-11-02 | Q3a.4 | Top planner fixed from the full sample; each other planner tested one-sided, α = 0.025/5; labels tied within δ / top ahead / inconclusive; "unique best" only if all top ahead [OD-48] | item 7; D4; P24; Task 1 P6 | Ciro, 2026-11-02 |
| 2026-11-02 | Q3a.5 | Planner choice fixed from the full sample (not re-selected); English cost level by k = 2 or 4 anchor cells [OD-49]; labels exclusive in order; regret can be negative [OD-83] | item 8; N1; Task 1 P16 | Ciro, 2026-11-02 |
| 2026-11-02 | Q3b.1 | Guard in three states (passed / harm shown / not shown), unadjusted; labels "Yes, guard passed", "Yes, quality harm shown", "Yes, quality not shown either way"; "not shown" is not adopted and makes no quality claim [OD-52] | item 6; D3; P23; Task 1 P4 | Ciro, 2026-11-02 |
| 2026-11-02 | Q3b.2 | Outcomes in order with Task 1 labels (No (adjacency), No (any boundary-like constraint), Reverse, Yes (word identity…), Inconclusive) [OD-53]; the adjacency reading is a hypothesis; DUS and SetCommit do not measure broken words | R3 (Q3b.2 label overreach); P27; Task 1 P13 | Ciro, 2026-11-02 |
| 2026-11-02 | Q2.3 | Part (i), per-language speed: its own family m = 12 (16 with Nemotron), its SDE row (MGSM 7.3–15.1%; FLORES 3.6–7.2%) [OD-68] | item 5; Task 1 P18 | Ciro, 2026-11-02 |
| 2026-11-02 | Q2.4 numerator and labels | Numerator = words of the forced-length output (decided); pre-EOS words/s and the EOS share as sensitivity and flag (DT3) [OD-37]; labels "AR faster", "equivalent", "dLLM faster", "unresolved" (open intervals) | item 14; Task 1 P14, P21 | Ciro, 2026-11-02 |
| 2026-11-02 | §2.6 tokens per word | Canonical re-tokenization, one rule for all models; generated-token gap reported as a diagnostic [OD-89] | item 13; Task 2 P3 | Ciro, 2026-11-02 |
| 2026-11-02 | Q2.6 | Kernel share: sum of kernel durations, overlap recorded (`gpu_kernel_overlap_s`); union only if the overlap is material [OD-88] | item 12; Task 2 P16 | Ciro, 2026-11-02 |
| 2026-11-02 | §2.6 flags | Truncation-gap flag (DT5, 5 pp) and MMLU-ProX extraction-gap flag (DT6, 5 points); neither changes a label [OD-73] | item 15; Task 1 P23–P24 | Ciro, 2026-11-02 |
| 2026-11-02 | Q0.1 | LLaDA tokens per word 1.771 (es) and 1.073 (en): reported by `ref-main-idea` §2.2, Table 1, not re-measured; `decisions/04` §2 planning estimates 1.92 / 1.26 disagree; Q0.1 re-measures [OD-90] | item 16 (corrected by the coordinator) | Ciro, 2026-11-02 |
| 2026-11-02 | §2.1 V2 row; §2.2 FLORES row | τ = 0.9 sourced to 2509.26328 §4.2; FLORES cut after leading whitespace stripped (DT7) [OD-74] | R3; P31; Task 1 P25 | Ciro, 2026-11-02 |
| 2026-11-02 | §2.1, §2.5, Q0 | Planner naming: `results-schema.md` names; the `top-k` clash with ADR-0001 written in (no ADR now; OD-81); ordering score is a third axis (OD-82); DUS, SetCommit and PARD `published-only` (OD-45) | items 19–21 | Ciro, 2026-11-02 |
| 2026-11-02 | Q2.2, Q2.3, §9 | Design threats DT1 (Q2.3 full canvas), DT2 (Q2.2 secondary, not co-primary, OD-71), DT4 (timing order and clocks, OD-72) pointers | R2 T1–T7 (renamed DT1–DT7); Task 1 P19–P22 | Ciro, 2026-11-02 |
| 2026-11-02 | Q3b.3 SDE and table | ρ-consistent values; ρ = 0 as sensitivity | R2 ρ; P17 | Ciro, 2026-11-02 |
| 2026-11-02 | Q2.4 expectations | Peng: different pair (Llama-3.1-8B-Instruct, A800, FP16); Kim: block-wise dual cache, not our setting; Peng §5.1.2 flat throughput | R3; P25, P26 | Ciro, 2026-11-02 |
| 2026-11-02 | §2.5 table, §17 | Threshold: Jazbec Table 4 numbers (38.7 at NFE 32.1; Random 39.8 at 32 and 51.6 at 256); "collapses" removed | R3; P28 | Ciro, 2026-11-02 |
| 2026-11-02 | §17 | Nemotron Spanish: keyword search (0 hits), labelled as a keyword search | R3; P29 | Ciro, 2026-11-02 |
| 2026-11-02 | Q0.1, §6.0 | Vault-note content relabelled "reported"; mask-reveal sourced to `decoding/types.py:107–113` | R3; P30 | Ciro, 2026-11-02 |
| 2026-11-02 | §2.1 EOS bullet, §17 row 1 | LLaDA EOS suppression sourced to App. B.4 and B.6; Fast-dLLM v2 conversion sourced to §4.1; Nemo-FT row in §4.2 | R3 under-claims; P31 | Ciro, 2026-11-02 |
| 2026-11-02 | §8.3 | FLORES+ dev 997 / devtest 1012, labelled "reported" (vault note) | R3; P32 | Ciro, 2026-11-02 |
| 2026-11-02 | §7, §9, §12.1 | Line references: `manifest.py:87`; `plan.py:13-14`; `speed/ar.py:351` (`run_ladder`) | R3; P33 | Ciro, 2026-11-02 |
| 2026-11-02 | §14 | `datasets/es-handwritten-v1.jsonl`: 50 Spanish prompts, author Claude Code, not a human annotator and not a benchmark; source field OD-92 | item 23 (b) | Ciro, 2026-11-02 |
| 2026-11-02 | §1 | Column definitions point to `results-schema.md` | item "rules and columns" | Ciro, 2026-11-02 |

## Not applied to `spec-final/spec.md`

- Item 17 (deviation-log rows and Dream top-k 50 as OD-14): the deviation log is not in this file; Task 5's rows belong in `deviation-log.md`.
- Item 22 (union stop-set run, continuous-batching curve, Dream sweep stop, cut list X1–X19): deferred; recorded only as deferred in §12.2 and §2.1.
- Item 18 (a) and (e): kept [proposed] and deferred, as instructed.
- Item 23 (a): column selection belongs to Task 2; no column was added to the spec.
- The optional Nemotron E3a and Q2.8 contingencies: unchanged.
- The per-question precedence tables and the numeric rule values stay in `preregistration.md` (Task 1); the spec gives the labels and points there.

## Final cost totals (in `spec-final/spec.md`)

- Components (hours): pilot 25; E2 quality 234.4; E2 timing 159.0 (Q2.3 80.0, Q2.9 28, Q2.4 26.6, Q2.6 5, F2.3 19.4); E3a-1 84.3; E3a-2 192.0 (Fast-dLLM v2 143.4, LLaDA 48.6); E3b 30.
- Base: 724.7 ≈ 725. With the E3a pilot cells (+8): 732.7 ≈ 733. Upper end with the FLORES+ bucket (+27) and Qwen's second route (+18): 777.7 ≈ 778.
- Fast-dLLM v2 share of the base: 35%.
| 2026-11-02 | Shared definitions: Q3a.4 | α written as 0.025 / (K − 1), with the orchestrator's-reading label (confirmation pending); percentile (100 × α)th; K table (Fast-dLLM v2 and Nemotron 6, LLaDA 4, Dream 4) | re-review shared definitions | Ciro, 2026-11-02 |
| 2026-11-02 | Shared definitions: Q3b.1 labels | "Yes, guard not shown" replaces "Yes, quality not shown either way" everywhere in the spec | re-review shared definitions | Ciro, 2026-11-02 |
| 2026-11-02 | Shared definitions: references | Every "item N" now reads Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item N); D1–D6 cite `reviews/2026-11-02-spec-claude-review.md` §1; no bare "item N" or proposal-internal IDs remain | re-review shared definitions | Ciro, 2026-11-02 |
| 2026-11-02 | Shared definitions: freeze SHA | One destination: the approval line of `preregistration.md` (§11.4 and H9 text) | re-review shared definitions | Ciro, 2026-11-02 |
| 2026-11-02 | Shared definitions: F2.3 | 19.5 h in the cost table, the cut options and the subtotal (totals unchanged: 725 / 733 / 778) | re-review shared definitions | Ciro, 2026-11-02 |
| 2026-11-02 | Shared definitions: LLaDA E3a-2 | "deferred to the cut discussion (OD-46); cut X2 removes it"; inside the 192 h and the 725 / 733 / 778 h totals | re-review shared definitions | Ciro, 2026-11-02 |
| 2026-11-02 | §2.8 recomputation | Old six-step rule replaced by a pointer to `preregistration.md` §4 and §4.2 (D2 and D5 sentences kept as pointers) | re-review Task 3 item 1 | Ciro, 2026-11-02 |
| 2026-11-02 | Q3a.4 | α label, (100 × α)th percentile, K table | re-review Task 3 item 2 | Ciro, 2026-11-02 |
| 2026-11-02 | Q3b.1 | label name | re-review Task 3 item 3 | Ciro, 2026-11-02 |
| 2026-11-02 | Floor gate (§4 Q2.1) | [decided] only for point estimates and the removed MMLU-ProX clause; values stay [proposed, OD-33] | re-review Task 3 item 4 | Ciro, 2026-11-02 |
| 2026-11-02 | Minor: cut options | "X1–X19" → "X1–X20"; cut options in `open-decisions.md` §4 (lines 26, 732, H15) | re-review Task 3 item 6 | Ciro, 2026-11-02 |
| 2026-11-02 | Minor: pilot stop rule | Spanish MGSM only (§11.4) | re-review Task 3 item 6 | Ciro, 2026-11-02 |
| 2026-11-02 | Minor: H10 | Status as in `open-decisions.md`: done by the approval of 2026-11-02 | re-review Task 3 item 6 | Ciro, 2026-11-02 |
| 2026-11-02 | Minor: ParallelBench | Binary grammar score added to §2.6 (`decisions/02` §1.2; schema column 160; OD-87) | re-review Task 3 item 6 | Ciro, 2026-11-02 |
| 2026-11-02 | Minor: Q2.8 SDE table | Main row restored as "Q2.8 (main, ρ = 0.3-0.5)"; ρ = 0 row kept as sensitivity | re-review Task 3 item 6 | Ciro, 2026-11-02 |
| 2026-11-02 | Minor: IFEval rounding | Q3a.4 IFEval 4.6-7.3 pp, as in `preregistration.md` | re-review Task 3 item 6 | Ciro, 2026-11-02 |
| 2026-11-02 | Minor: Q2.3 part (i) row | Missing SDE-unadjusted cell added | re-review Task 3 item 6 | Ciro, 2026-11-02 |
| 2026-11-02 | Minor: Q2.3 Cells | Garbled sentence repaired; V2 primary timing point sentence restored | re-review Task 3 item 6 | Ciro, 2026-11-02 |
| 2026-11-02 | Minor: Peng hedge | Restored: "when the batch size is small (e.g., batch size of 2 for 5-shot and batch size of 4 for 0-shot)" | re-review Task 3 item 6 | Ciro, 2026-11-02 |
| 2026-11-02 | Minor: code line | `count.py:21` → `count.py:16` (class line) | re-review Task 3 item 6 | Ciro, 2026-11-02 |
| 2026-11-02 | §10 harness work | HF `generate` timing path must save output ids (`src/dllm_planners/speed/ar.py` lines 326–334 discard them today) | re-review Task 3 item 7 | Ciro, 2026-11-02 |
