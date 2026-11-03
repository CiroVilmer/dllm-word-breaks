# Task 3 proposal: `spec-final/spec.md` (2026-11-02)

- **Covers:** `spec-final/spec.md` only. Changes to `preregistration.md`, `results-schema.md` and `open-decisions.md` are listed as cross-file effects for Tasks 1, 2 and 4. Nothing was edited; nothing was committed.
- **Review IDs handled:** D1, D2 (spec side), D3, D4, D5, D6; the five errata (review §2); R1 M1, R1 M5; the six R1 minors in `spec.md`; R2 §3.4 (SDE, cost, design threats); R2 T1–T7 (pointers); R3 §3.5 (labels, line numbers); R3 planner naming. New findings are marked N1–N2.
- **Status:** proposal for phase 2. Not reviewed by a human.
- **Evidence standard:** every new factual statement was read in a PDF (`pdftotext -layout` or `-raw`, page numbers given), in the code (file:line), or recomputed. The recomputed cost and SDE formulas first reproduce the values already in the spec (see §3 and §4), so the changed numbers rest on the same model.

---

## 1. Change table

| # | Review ID | Verdict | Priority | Needs Ciro? | One-line summary |
|---|---|---|---|---|---|
| P1 | D1 | accept | A | no | Record the D1 resolution in the header (L9), in Q2.3 (L324) and in H10 (L768). No `CONFLICT-n` remains. |
| P2 | D1 | accept | A | no | Dream batch sweep in §2.4 (L93), the Dream row of §2.1, Q2.4 (L340–L353), §9 (L619) and §12.3 item 6. |
| P3 | D6, R3 | accept | A | no | Q2.7: dInfer and Uno restated as in `decisions/01` (errata applied), with quotes checked in the PDFs. |
| P4 | errata (PARD) | modify | A | no | PARD is the leftmost accepted prefix under a threshold (2607.24306 §3). Fix L107, L454 and the "PARD k" knob at L457. Family mapping: P34. |
| P5 | errata (Fayyaz) | accept | A | no | Q2.2 "Why": English is the source language in the 25-language run (Fig. D.1); English output exists elsewhere (§2, WMT23 de→en). |
| P6 | errata (LLaDA count) | accept | B | no | spec.md has no such count. The Q2.4 "most-cited" justification gets the measured count: 73 of 84 PDFs (case-insensitive), 69 (exact case). |
| P7 | R1 M1 | accept | A | no | §17 gets three rows: faster-GPU numerics, chat template (including Qwen's default system prompt), step budget. The dangling §7 reference then resolves. |
| P8 | R1 M5 | accept | B | no | Labels: LLaDA E3a-2 [proposed]; v1 cache out of scope [proposed]; Dream and Nemotron E3 tiers [proposed]; excluded-model line added; optional AR continuous-batching curve [proposed]. |
| P9 | R1 minor | modify | B | yes | Dream timed with seed 0: argued from the code. Flagged, because timing one seed narrows a decided "2 seeds" (needs Ciro). |
| P10 | R1 minor | accept | B | no | Fast-dLLM v2 primary timing point (sub-block cache off) labelled [proposed], with the sourced reason (2509.26328 §4.3, Fig. 6a). |
| P11 | R1 minor | accept | B | no | LLaDA cell naming: `LL-k` is the cell; `top-k-schedule` is the harness count rule. Clash in OD-75. |
| P12 | R1 minor | accept | A | yes | F2.3 forced-length timing (decisions/05, OD-23) is not in the cost table. About 19 h at 100 items per language; the L = 512 point overlaps Q2.4's batch 1. |
| P13 | R1 minor | accept | B | no | Cost-assumption labels A1–A8 become CM1–CM8. ADR-0001 retires the letters A–D and the labels C1–C3 in new notes and code; CM avoids the A-series clash with `open-decisions.md` §5 without reusing a retired label. |
| P14 | R1 minor | accept | B | no | `≤` vs `<`: drop the inequality. `decisions/02` §3 says "inside ±δ"; the boundary convention goes in `preregistration.md` §1. |
| P15 | R2 SDE | accept | A | yes | Q3b.1 guard reach: one-sided and unadjusted. MGSM 3.5–6.1 pp (depends); IFEval 2.4–4.1 pp (can decide); FLORES 0.23–0.47 chrF++ (can decide). |
| P16 | R2 SDE | accept | B | no | Q2.3 FLORES at n−50: 3.4–7.0%. Q2.4 with t(18): 2.7–6.9%. Q2.8 at ρ = 0 (sensitivity): cannot decide. |
| P17 | R2 SDE | accept | A | yes | ρ consistency: Q3b.3 uses √(2(1−ρ)) with ρ = 0.3–0.5, which changes its verdict. ρ = 0 kept as sensitivity. |
| P18 | R2 cost | accept | A | no | Q2.3 ≈ 80 h (with Dream, AR loop check on all four benchmarks). Q2.4 ≈ 27 h (with Dream). E2 timing 140–167 h. Tier-1 729–774 h with the optional items. X10 saves about 37 h, not 50. |
| P19 | R2 cost | modify | B | no | A7/CM7: the 0.318 is derived from the table, and the calibration target (0.292, −16 h) is stated. Sensitivity added. The `bench plan` fallback mismatch is N2 (P37). |
| P20 | R2 T1–T7 | accept | B | no | One-line pointers to design threats T1–T7 in Q2.2, Q2.3, Q2.4, §2.2, §2.6 and §9. Name collision with shells flagged. |
| P21 | D2 | accept | A | no | §2.7 outcome bullets and §2.8 rule 5 replaced by a summary and a pointer. Rule 5 ("never as No") contradicted D2. |
| P22 | D5 | accept | A | yes | Freeze by commit SHA before the pilot (§11.4, rule 6 of §2.8, H9). Default for the exposure gate's human zone (Q3a.3). |
| P23 | D3 | accept | A | no | Q3b.1 guard: three outcomes (passed; harm shown; not shown), with the "what changes" bullets. |
| P24 | D4 | accept | A | no | Q3a.4: top planner fixed from the full sample; each other planner tested against it, one-sided, as an intersection-union test. |
| P25 | R3 | accept | A | no | Q2.4: Peng et al. pair Fast-dLLM v2 with Llama-3.1-8B-Instruct, on an A800 in FP16. "Same pair" is removed. |
| P26 | R3 | accept | A | no | Q2.4: Kim et al.'s Fig. 4 is block-wise decoding with dual cache, not our setting. Peng §5.1.2 gives the flat-throughput result for LLaDA. |
| P27 | R3 | accept | A | no | Q3b.2: neither DUS Table 11 nor SetCommit Fig. 3 measures broken words. "The known adjacency effect" is removed. |
| P28 | R3 | accept | B | no | Threshold "collapses" (L104, L831) becomes the Table 4 numbers. The Random figures are at a stated budget. |
| P29 | R3 | accept | B | no | Nemotron: "Spanish ability is unreported" gets its keyword search (0 hits) and its label. |
| P30 | R3 | accept | B | no | Vault notes are not [sourced] (L260, L496). The mask-reveal fact is sourced to `decoding/types.py:107–113`. |
| P31 | R3 | accept | B | no | Under-claims sourced: LLaDA App. B.4 and B.6 (EOS suppression, pure-diffusion setting); Fast-dLLM v2 §4.1 and §4.2 (conversion, threshold 0.9); Table row Nemo-FT. |
| P32 | R3 | accept | B | no | FLORES+ splits: dev 997 and devtest 1012 labelled "reported" (vault note; not checked on the Hub). |
| P33 | R3 | accept | B | no | Line numbers: `manifest.py:87`; `plan.py:13–14` for the AR quote; `speed/ar.py:351` (`run_ladder`). |
| P34 | R3 naming | modify | A | yes | §2.5 gets a naming bullet: count × grouping, ordering as a third axis, harness names, and the `top-k` clash (OD-75). PARD, DUS and SetCommit family statements. |
| P35 | N1 (new) | flag | B | yes | Q3a.5 regret: each resample re-selects the planners, so R ≥ 0 by construction. The "carries over" rule depends on this. No edit proposed. |
| P36 | N2 (new) | flag | B | no | `bench.py plan` fallback charges threshold cells one forward per token, about 2.5× the TPF model in §12. The hours printed by the bench will not match §12. |

Needs Ciro: P9, P12, P15, P17, P22, P34, P35. Total: 36 rows.

Rejected findings: none. Modified: P4, P9, P19, P34. Flags only: P35, P36.

---

## 2. Changes

### P1 — D1 record (header, Q2.3, H10)

**Evidence checked:** `decisions/01` Q2.3 (correction paragraph) and `decisions/03` §1 (Dream row, "corrects 'no batch sweep'") both say the sweep was restored on 2026-11-02, matching `decisions/04` §7 and §8. The spec's L9 claims "no pair of decision items conflict", which hides the conflict that D1 resolved.

**Old (L9):**
> - **Conflicts.** I found no pair of decision items that conflict with tied or missing dates. The near-conflicts I checked and how each resolves are in `open-decisions.md` §1. So this spec has no `CONFLICT-n` item.

**New:**
> - **Conflicts.** One conflict between decision files was resolved by Ciro on 2026-11-02 (D1). `decisions/01` Q2.3 and `decisions/03` §1 had "Dream at batch 1 only, no batch sweep", while `decisions/04` §7 kept the sweep. Ciro kept the sweep; the earlier text is corrected in those files. No `CONFLICT-n` item remains open. Other near-conflicts and how each resolves are in `open-decisions.md` §1.

**Old (L324):**
> Dream vs Qwen2.5-7B (batch 1 only, no batch sweep)

**New:**
> Dream vs Qwen2.5-7B (batch 1 here; Dream's batch sweep is Q2.4; the earlier "batch 1 only" text was corrected on 2026-11-02, D1)

**Old (L768):**
> | H10 | Resolve every `CONFLICT-n` (none found in this run; confirm that reading of the near-conflicts in `open-decisions.md` §1). | |

**New:**
> | H10 | Confirm the reading of the near-conflicts in `open-decisions.md` §1. The Dream batch-sweep conflict was resolved by Ciro on 2026-11-02 (D1); no `CONFLICT-n` remains open. | |

**Cross-file effects:** `open-decisions.md` §1 should record the D1 resolution (Task 4). `decisions/01` and `03` already carry the correction.

### P2 — D1: Dream batch sweep (§2.1, §2.4, Q2.4, §9, §12.3)

**Evidence checked:** `decisions/04` §7 and §8 (sweep kept); `decisions/01` Q2.4 (third pair added, "Dream vs Qwen2.5-7B as a second full-canvas sweep"). Peng et al. §5.1.2 (read in the PDF): DLM throughput "remains consistent across different batch sizes" until it "hits GPU memory limits"; OOM at batch 16 and 64 for the two prompt lengths. Kim et al. §3.5 (read in the PDF): naive, no-block DLM is omitted from the batch study "as prior work shows it does not benefit from batching". Both support the flat-throughput expectation for a full-canvas, no-cache model.

**Old (L93):**
> - Q2.4 sweeps the batch from 1 until out-of-memory, static batches, output forced to the same fixed length for AR and dLLM, one prompt-length bucket per batch [decided: Ciro, 2026-11-02].

**New:**
> - Q2.4 sweeps the batch from 1 until out-of-memory for three dLLM–AR pairs (Fast-dLLM v2 with sub-block cache on and off; LLaDA; Dream), each against its AR partner. Static batches; output forced to the same fixed length for AR and dLLM (for Dream, the canvas); one prompt-length bucket per batch [decided: Ciro, 2026-11-02; Dream added by D1, 2026-11-02].

**Old (§2.1 Dream row, fragment):**
> steps = cap / k: k = 2 and 4 in E2 [decided: Ciro, 2026-11-02] |

**New:**
> steps = cap / k: k = 2 and 4 in E2 [decided: Ciro, 2026-11-02]; batch sweep in Q2.4 [decided, D1] |

**Old (L340):**
> - **Question.** On the L4, from which batch size does the AR produce more output words per second than the dLLM, in Spanish and in English, for two dLLM families?

**New:**
> - **Question.** On the L4, from which batch size does the AR produce more output words per second than the dLLM, in Spanish and in English, for three dLLM–AR pairs?

**Old (L342, fragment):**
> LLaDA is [agent's call] (the most-cited dLLM in the papers folder; OD-36).

**New:** (see P6 for the full bullet; add the Dream bullet after this one)
> LLaDA is [agent's call] (the most-cited dLLM in the papers folder: 73 of 84 PDFs mention it case-insensitively, 69 with exact case; measured this session with `pdftotext -layout`; OD-36).
>
> - **Full canvas, Dream:** Dream-v0-Instruct-7B at its primary point (`DR-k2`, timing seed 0, see OD-68) vs Qwen2.5-7B-Instruct (`QW-ar`, Dream route) [decided: D1, 2026-11-02].

**Old (L344, fragment):**
> prompts from MGSM-0 (es and en buckets), forced length 512 tokens (the MGSM cap);

**New:**
> prompts from MGSM-0 (es and en buckets), forced length 512 tokens (the MGSM cap; for Dream, a 512-token canvas, so the prompt plus canvas is within its 2048 limit for MGSM-0 prompts);

**Old (§9, L619, fragment):**
> A larger GPU only if a question needs it (for example LLaDA's batch sweep beyond OOM)

**New:**
> A larger GPU only if a question needs it (for example the LLaDA and Dream batch sweeps beyond OOM)

**Old (§12.3 item 6):**
> 6. E2 timing (Q2.3, Q2.4, Q2.6, Q2.9) once timing mode and batching exist.

**New:**
> 6. E2 timing (Q2.3, Q2.4 including Dream's sweep, Q2.6, Q2.9) once timing mode and batching exist.

**Cross-file effects:** `shells.md` needs F2.2 (batch sweep) to include Dream; Task 2 owns that. `open-decisions.md` OD-80 (Dream OOM point and cost, see §5).

### P3 — D6 and the errata on Q2.7 (dInfer, Uno)

**Evidence checked:**
- 2510.08666 (dInfer), abstract: "Through this combination of algorithmic innovations and system enhancements ... on LLaDA-MoE. At batch size 1 ... on 8× H800 GPUs ... dInfer delivers a 10× speedup over Fast-dLLM while maintaining similar model performance." §4.2: "dInfer achieves over 10× speedup (a TPS of 680.71) over Fast-dLLM (a TPS of 63.61) across the six benchmarks." The paper gives no system-only figure, so "from systems work alone" is false.
- 2609.04010 (Uno), introduction: "practical acceleration should be evaluated at realistic batch sizes"; baselines "EAGLE-3 ... and DFlash"; DFlash is described as "a 1.05B-parameter diffusion drafter" (its baselines section). The decided wording "speculative AR baselines" holds for the target model but not for DFlash's drafter. D6 keeps the decided wording; the nuance is noted here.

**Old (L377):**
> - **Out of scope, with reasons** [decided]: optimized engines (vLLM, SGLang), because our dLLMs run in a research loop with no engine of comparable maturity (dInfer reports 10× over Fast-dLLM from systems work alone, reported by agent, unverified, 2510.08666); speculative decoding, a project in itself.

**New:**
> - **Out of scope, with reasons** [decided]: optimized engines (vLLM, SGLang), because our dLLMs run in a research loop with no engine of comparable maturity. Optimized AR against a research-loop dLLM would mostly measure engineering. For scale, dInfer reports about 10× over Fast-dLLM from algorithmic changes (new decoding methods) and system changes together, on LLaDA-MoE with 8×H800 [sourced: 2510.08666, abstract and §4.2, read in the PDF]. Speculative decoding: it is a project in itself.

**Old (L378):**
> - **Stated limitation:** Uno (2609.04010) argues that a practical dLLM has to beat a speculative AR (reported by agent and by issue #12, unverified by me). Our results speak only to same-engine comparisons.

**New:**
> - **Stated limitation:** Uno (2609.04010) says that "practical acceleration should be evaluated at realistic batch sizes", and it uses speculative AR baselines (EAGLE-3, DFlash) [sourced: 2609.04010, introduction, read in the PDF]. Our results speak only to same-engine comparisons.

**Cross-file effects:** `open-decisions.md` §3.4 or §5 (Task 4): no change to the decision. `decisions/01` Q2.7 is already corrected.

### P4 — PARD (§2.5 row, E3a-2)

**Evidence checked:** 2607.24306 §3 (read in the PDF): "PARD applies the same criteria [confidence, margin, entropy] but restricts unmasking to the leftmost accepted prefix", falling back to "the leftmost masked position" if the prefix is empty. The "static leftmost-k" rule is the paper's own baseline ("Leftmost (k=2)", Table 1, "a static leftmost variant, which always unmasks a fixed number (k) of leftmost positions"). So "PARD (static leftmost-k)" misnames PARD. PARD's knob is its threshold, not k.

**Old (L107):**
> | PARD (static leftmost-k) | yes | no | no | 1 in E3a-2, 2 in E3b | no |

**New:**
> | PARD (leftmost accepted prefix under a threshold, 2607.24306 §3) | yes | no | no | 1 in E3a-2, 2 in E3b | no |

**Old (L454, fragment):**
> PARD (static leftmost-k); DUS (only if a CPU check shows it applies with sub-block 8, OD-45)

**New:**
> PARD (leftmost accepted prefix under a threshold, 2607.24306 §3); DUS (only if a CPU check shows it applies with sub-block 8, OD-45)

**Old (L457, fragment):**
> (τ, factor f, EB γ, PARD k, DUS dilation)

**New:**
> (τ, factor f, EB γ, PARD threshold, DUS dilation)

**Cross-file effects:** `decisions/01` §5 and `decisions/03` (not spec files): the erratum for "static leftmost-k" is already applied in `decisions/01`; `decisions/03` does not mention PARD. Family mapping: see P34.

### P5 — Fayyaz et al. (Q2.2 "Why")

**Evidence checked:** 2610.25835 (Fayyaz et al.): Fig. D.1 caption: "DiffusionGemma translates the same 200 English FLORES sentences into 25 languages ... English ... is the source language, so it has no cost." Spanish is one of the 25 (Table D.1). WMT23 German-to-English translation is a task in §2 ("Setup"), which precedes §3 at the PDF's section heading.

**Old (L318):**
> - **Why** [decided text]: it tests Fayyaz et al.'s double multilingual tax with English measured; they had no English output (reported by agent; Fayyaz uses DiffusionGemma, [sourced: 2610.25835, keyword search shows Spanish among its 25 languages]).

**New:**
> - **Why** [decided text, erratum 2026-11-02]: it tests Fayyaz et al.'s double multilingual tax with English measured. In their 25-language run English is only the source language, so it has no measured cost (2610.25835, Fig. D.1 caption); they do generate English elsewhere, for example German-to-English on WMT23 (§2) [sourced, read in the PDF]. Spanish is among their 25 languages (Table D.1).

**Cross-file effects:** none beyond `decisions/01` Q2.2, which already carries the erratum.

### P6 — LLaDA citation count (errata 1)

**Evidence checked:** `pdftotext -layout` over the 84 PDFs in `literature/pdfs/`, grep case-insensitive for "llada": 73 files; exact case "LLaDA": 69 files. Matches the review's R3 row 41.

**Edit:** the count is inserted in P2's Q2.4 bullet (above). `spec.md` has no other occurrence of the 64 figure.

### P7 — §17 risks (R1 M1)

**Evidence checked:** `ARCHITECTURE.md` line 99 ("Known gap": on the `dllm-ids` route the AR's `prompt.system` stays `null` even when the dLLM's template injects a default system prompt, e.g. "You are a helpful assistant." for Qwen2.5). `decisions/04` §3 D (bf16 numerics can differ across GPUs; "greedy outputs could change", agent's hypothesis). Step budget: §7 row "Step budget" in this spec; LLaDA App. B.6 gives the authors' steps as "the answer length" (read in the PDF).

**Old (end of §17 table, last row):**
> | Nemotron's Spanish ability is unreported | Q2.8 compares modes within Nemotron, so a weak Spanish level affects both modes [hypothesis]. |

**New:** (replace this row with the four rows below; the Nemotron row is changed in P29)
> | **Faster-GPU numerics.** If quality grids run on a faster GPU (open until pilot timings exist, §7), bf16 numerics can differ across GPUs and greedy outputs can change [hypothesis; `decisions/04` §3 D]. | Every contrast runs on one GPU type; `gpu_name` is recorded in every row; timing stays on one L4 (§7, §9). |
> | **Chat-template mismatch.** LLaDA and Llama-3 use different tokenizers and templates (`own-template`). On the `dllm-ids` route the AR also reads the default system prompt that the Qwen2.5 template injects, which its own template would not add [sourced: `ARCHITECTURE.md` line 99, "Known gap"]. | Same prompt text and cap on both sides; the Qwen AR route per pair is open (OD-17); the system prompt the AR reads is recorded per run; a change of route is a recorded deviation. |
> | **Step budget differs between the paradigms.** The AR takes one forward per token and stops at EOS; LLaDA and Dream take cap / k forwards and never stop early; threshold models take a text-dependent number [sourced: `runs/profiles.py:329`, Dream `early_exit=False`; LLaDA App. B.6]. | Same cap; output cut at the first end-of-text token; cost reported as forwards, FLOPs and seconds per item and per word (§2.6, §7); Q2.4 forces the output length for both sides. |
> | Nemotron's Spanish ability is not reported in its paper (P29) | See P29. |

**Cross-file effects:** §7 "Listed as a risk (§17)" now resolves. `open-decisions.md` need no change.

### P8 — labels from `decisions/03` §1 and §2 (R1 M5)

**Evidence checked:** `decisions/03` §1 table: the LLaDA row "E3a-2 if budget allows" has no label; the Dream and Nemotron tiers ("1 for E2 quality, 2 for E3") have none; the "Excluded" list has no label except SDAR-8B-Chat (decided). `decisions/03` §2: "Porting the v1 cache is out of scope" has no label. `decisions/01` Q2.5: the continuous-batching AR curve "could be added".

**Old (L455):**
> - LLaDA (if budget allows [decided, `decisions/03` §1]): `factor`; EB-Sampler; DUS; plus the E3a-1 top-k points. `threshold` is not run under pure diffusion.

**New:**
> - LLaDA (if budget allows [proposed: `decisions/03` §1, unlabelled; OD-70]): `factor`; EB-Sampler; DUS; plus the E3a-1 top-k points. `threshold` is not run under pure diffusion.

**Old (L810):**
> - Porting the Fast-dLLM v1 KV cache to LLaDA and Dream [decided text, `decisions/03` §2].

**New:**
> - Porting the Fast-dLLM v1 KV cache to LLaDA and Dream [proposed: `decisions/03` §2, unlabelled; OD-71].

**Old (L43, end of the first §2.1 paragraph):**
> Only the large models are in scope. Fast-dLLM v2 1.5B, Qwen3-0.6B MDLM, Qwen2.5-1.5B-Instruct and Qwen3-0.6B are excluded from the plan, the pilot included [decided: Ciro, 2026-11-02, `decisions/03` header and §1].

**New:** (same sentence, followed by:)
> Other models considered and excluded: SDAR-8B-Chat [decided: Ciro, 2026-11-02]; LLaDA-1.5, LLaDA2.x-mini (about 32.5 GB), DiffusionGemma (about 52 GB), DreamReasoner-8B, dParallel, SDAR 1.7B/4B and LLaDA-MoE [proposed: `decisions/03` §1, unlabelled; OD-73]. Reasons are in `decisions/03` §1. The tiers of the models in E3 are [proposed: `decisions/03` §1, unlabelled; OD-72]: Dream and Nemotron are tier 2 for E3.

**Old (L359, fragment):**
> An AR curve with HF continuous batching may be added, labelled as an engine ceiling, not as the paradigm comparison [decided text, `decisions/01` Q2.5].

**New:**
> An AR curve with HF continuous batching is an optional add-on, labelled as an engine ceiling, not as the paradigm comparison [proposed, optional: `decisions/01` Q2.5 says it "could be added"; not costed in §12; OD-74].

**Cross-file effects:** Task 4 writes OD-70 to OD-74 (text in §5).

### P9 — Dream timing seed (Q2.3) [needs Ciro]

**Evidence checked:**
- `src/dllm_planners/decoding/planners/count.py:173–183`: the Dream step count `k = dream_transfer_count(n masked, step, steps, eps)` depends only on the number of masked positions and the step index.
- `src/dllm_planners/runs/profiles.py:329`: Dream's stop policy has `early_exit=False`.
- So the forward count is cap / k for every seed, and the input shapes do not depend on the sampled tokens. The seed changes which tokens are chosen, not the work per forward [hypothesis: the per-forward time does not depend on the sampled values; not measured].

**Old (L325, fragment):**
> Dream is timed with seed 0 only [proposed: spec-writer, OD-15].

**New:**
> Dream is timed with seed 0 only [proposed: spec-writer, OD-15; needs Ciro, because it narrows the decided "2 seeds" for timing, OD-68]. The argument is in the code: Dream's forwards per item are cap / k, because the step count depends only on the masked count and the step, and there is no early exit (`count.py:173–183`, `profiles.py:329`). The sampled values change neither the shapes nor the forward count, so seed 0 measures the same work as seed 1 [hypothesis: per-forward time does not depend on the sampled tokens]. If the pilot logs wall times for both seeds, compare their medians; this needs no extra run.

**Cross-file effects:** OD-15 covers the seeds; a new OD-68 covers the timing choice (§5).

### P10 — Fast-dLLM v2 primary timing point (Q2.3)

**Evidence checked:** 2509.26328 §4.3 (read in the PDF): "the cache introduces negligible gains when the batch size is small (and memory bandwidth is underutilized), it provides substantial speedup in the compute-bound regime, such as when the batch size is 32." Fig. 6a: "caching has no observable effect on model accuracy". So at batch 1, sub-block cache on and off should time about the same [hypothesis for the L4].

**Old (L325, fragment):**
> Every speed point of each dLLM (`V2-t0.9`; `LL-k2`, `LL-k4`; `DR-k2`, `DR-k4`; `NM-t0.9`)

**New:**
> Every speed point of each dLLM (`V2-t0.9`; `LL-k2`, `LL-k4`; `DR-k2`, `DR-k4`; `NM-t0.9`). The Fast-dLLM v2 primary timing point is `V2-t0.9`, with sub-block cache off [proposed; OD-69]; `V2-t0.9-sbc` is timed in Q2.4 and reported descriptively here. Reason: Fast-dLLM v2 finds the sub-block cache gives negligible gains at small batch and no accuracy effect [sourced: 2509.26328 §4.3 and Fig. 6a, read in the PDF]

**Cross-file effects:** OD-69 (§5).

### P11 — LLaDA cell naming (§2.1, §2.5)

**Evidence checked:** `count.py:58` (`ScheduledTopK.name = "top-k-schedule"`, steps from the MDLM linear schedule); `count.py:21` (`TopK.name = "top-k"`, fixed k). ADR-0001's `top-k` row says "LLaDA: k = L/N fijo". The LLaDA cell `LL-k{2,4}` runs the `top-k-schedule` rule, while the E3a-1 text calls the same cells "top-k × co-reveal". Whether the two rules give the same k per step for LLaDA's cells was not checked (`linear_transfer_schedule` is not read).

**Old (§2.1 LL-k row, fragment):**
> fixed tokens per step, low-confidence order (`top-k-schedule`, steps = cap / k)

**New:**
> fixed tokens per step, low-confidence order (cell name `LL-k`; harness count rule `top-k-schedule`, steps = cap / k; naming in OD-75)

**Cross-file effects:** OD-75 (§5).

### P12 — F2.3 forced-length timing missing from the cost table [needs Ciro]

**Evidence checked:** `shells.md` F2.3 (read): "Forced lengths [proposed: spec-writer, OD-23]: 128, 256, 512 tokens on MGSM-0 prompts." Not costed in §12.2.

**Cost (formula in §3):** batch 1, 100 items per language (200 items), three lengths, five models (Fast-dLLM v2; LLaDA k = 2; Dream k = 2; Qwen; Llama HF timing): **≈ 19 h** (V2 3.8, LLaDA 3.9, Dream 5.6, Qwen 3.0, Llama 3.2). At 50 items per language: ≈ 10 h. The L = 512 point at batch 1 overlaps Q2.4's batch 1 (same prompts, same forced length), so the two should share runs; that saves at most the 512 share of F2.3 [hypothesis: Q2.4 uses MGSM-0 prompts at 512].

**Old (§12.2 row, the E2 timing Q2.6 row, fragment):**
> | E2 timing: Q2.6 | 20 items/language/path | ≈ 5 |

**New:** (add one row below this one)
> | E2 timing: F2.3 forced lengths 128/256/512 (batch 1) | MGSM-0 prompts, 100 items per language, the five timed models; overlaps Q2.4's batch 1 at 512 (count once) [proposed; OD-79] | ≈ 19 (≈ 10 at 50 items per language) |

**Cross-file effects:** the E2 timing subtotal in P18 includes this row only if Ciro accepts it (OD-79). Task 4 adds OD-79.

### P13 — cost-assumption labels (§12.1)

**Evidence checked:** ADR-0001 (planner naming): "No se usan las letras A/B/C/D ni los rótulos C1-C3" (the letters A–D and labels C1–C3 are not used in new notes or code). `open-decisions.md` §5 already uses A1–A8 for its arguments; the spec's A1–A8 (§12.1) duplicate those labels.

**Old (the eight row labels, one line each; change only the label):**
> | A1 | Trace-mode seconds per forward
> | A2 | Full-canvas per-forward time
> | A3 | Block-model per-forward time
> | A4 | AR: 0.060 s per token
> | A5 | Prompt tokens
> | A6 | Output tokens of stopping models
> | A7 | Timing mode costs as much as trace mode
> | A8 | Q2.4: forced length 512

**New:** the same rows with CM1 to CM8 as labels (for example `| CM1 | Trace-mode seconds per forward`).

**Cross-file effects:** `open-decisions.md` §5 keeps A1–A8; no clash remains.

### P14 — "≤" vs "<" (§2.7, Q2.2)

**Evidence checked:** `decisions/02` §3: "No: the 90% CI lies inside ±δ" (no inequality). `preregistration.md` L33 uses "<" and the spec uses "≤". The boundary convention belongs in one place.

**Old (L178, fragment):**
> A 10% ratio margin is applied on the log scale: |mean log ratio| ≤ log 1.10 = 0.0953.

**New:**
> A 10% ratio margin is applied on the log scale: δ_log = log 1.10 = 0.0953. The boundary convention is stated once, in `preregistration.md` §1.

**Old (L311, fragment):**
> δ = 10% (|mean log ratio| ≤ 0.0953)

**New:**
> δ = 10% (δ_log = 0.0953, §2.7)

**Cross-file effects:** Task 1 fixes the boundary wording in `preregistration.md` §1.

### P15 — guard reach (Q3b.1, §2.8) [needs Ciro]

**Evidence checked:** Recomputed (python `statistics.NormalDist`). The current guard column reproduces as a one-sided Holm reach with m = 4: (z₀.₉₈₇₅ + z₀.₈₀) × SD / √n with SD 0.224–0.387 for MGSM and IFEval and 3–6 chrF++ for FLORES. The reviewer's R2 point: the guard is a one-sided pass/fail, and its planning reach should be unadjusted, (z₀.₉₅ + z₀.₈₀) × SD / √n = 2.487 × SE. Results: MGSM 3.52–6.09 pp; IFEval 2.39–4.14 pp; FLORES 0.234–0.469 chrF++. With the decided δ, MGSM depends (upper end 6.1 > 5), IFEval can decide (4.1 ≤ 5), FLORES can decide (0.47 ≤ 2). This is a planning value, labelled as such; the choice (unadjusted or Holm-adjusted) is [proposed]; OD-83.

**Old (§2.8 table row, fragment):**
> | Q3b.1 (guard, non-inferiority reach) | MGSM / IFEval / FLORES | 250 / 541 / 1012 | 4 | see `preregistration.md` §4 | 4.4-7.6 pp / 3.0-5.1 pp / 0.29-0.58 | 5 pp / 5 pp / 2 | depends / can (narrowly) / can |

**New:**
> | Q3b.1 (guard, one-sided reach, unadjusted; OD-83) | MGSM / IFEval / FLORES | 250 / 541 / 1012 | 1 | 3.5-6.1 pp / 2.4-4.1 pp / 0.23-0.47 | — | 5 pp / 5 pp / 2 | depends / can / can |

**Old (Q3b.1 SDE bullet):**
> - **SDE.** 0.29-0.84 across benchmarks: can decide. Guard reach: MGSM 4.4-7.6 pp (depends), IFEval 3.0-5.1 pp, FLORES 0.29-0.58.

**New:**
> - **SDE.** 0.29-0.84 across benchmarks: can decide. Guard reach (one-sided, unadjusted; OD-83): MGSM 3.5-6.1 pp (depends), IFEval 2.4-4.1 pp (can decide), FLORES 0.23-0.47 chrF++ (can decide).

**Cross-file effects:** `preregistration.md` §3 and the SDE table (Task 1): the same values; the review's preregistration row "4.4-7.6 pp / 3.0-5.1 pp / 0.29-0.58" must change.

### P16 — SDE arithmetic (§2.8 table, Q2.3, Q2.4, Q2.8)

**Evidence checked:** recomputed. Q2.3 FLORES n−50 = 962: 3.42–6.96% (the spec has 3.5–6.9). Q2.4 with the t distribution, 18 df (t₀.₉₇₅ ≈ 2.100, t₀.₈₀ ≈ 0.862): 2.7–6.9% (z gave 2.5–6.5). Q2.8 MMLU-ProX at ρ = 0 (SD √(2 p_d) = 0.548–0.775), m = 2: Holm 7.0–9.9 pp; unadjusted 6.3–9.0 pp; at n = 588 "cannot decide". The spec's ρ = 0.3–0.5 values (4.9–8.2 pp Holm) are unchanged.

**Old (§2.8 table row Q2.3 FLORES, fragment):**
> | 1012 (962) | 6 | — | 3.3-6.8% (3.5-6.9%) | 10% | can decide |

**New:**
> | 1012 (962) | 6 | — | 3.3-6.8% (3.4-7.0%) | 10% | can decide |

**Old (§2.8 table row Q2.4, fragment):**
> | 10 + 10 | — | 2.5-6.5% | — | 10% | can decide per batch size |

**New:**
> | 10 + 10 | — | 2.7-6.9% (t, 18 df) | — | 10% | can decide per batch size |

**Old (Q2.4 SDE bullet):**
> - **SDE.** With 10 measured runs per side and a run-to-run CV of 2-5% [hypothesis], 2.5-6.5%: can decide per batch size.

**New:**
> - **SDE.** With 10 measured runs per side and a run-to-run CV of 2-5% [hypothesis], 2.7-6.9% (t distribution, 18 df): can decide per batch size.

**Old (§2.8 table row Q2.8, add the sensitivity row after it):**
> | Q2.8 | MMLU-ProX | 588 (538) | 2 | 4.5-7.5 pp | 4.9-8.2 pp (5.1-8.6) | 5 pp | depends (cannot at n − 50) |

**New:** keep this row, then add:
> | Q2.8 (sensitivity, ρ = 0; P17) | MMLU-ProX | 588 | 2 | 6.3-9.0 pp | 7.0-9.9 pp | 5 pp | cannot decide at this n |

**Cross-file effects:** `preregistration.md` rows for Q2.3 FLORES, Q2.4 and Q2.8 (Task 1): the same numbers.

### P17 — ρ consistency for Q3b.3 [needs Ciro]

**Evidence checked:** Recomputed. The §2.8 DiD assumption is SD = √(2 p_d (1 − ρ)) with ρ = 0.3–0.5. The Q3b.3 row uses "√2 × the above", which is ρ = 0. Using the stated range, the factor is √(2(1 − ρ)) = 1.00–1.18. Holm m = 4: MGSM 0.42–1.00, IFEval 0.29–0.68, FLORES 0.42–0.99 (ρ = 0.3–0.5). Unadjusted: 0.35–0.84, 0.24–0.57, 0.35–0.83. The current values (0.60–1.20, 0.41–0.81, 0.59–1.19) are the ρ = 0 numbers.

**Recommendation:** adopt the stated range (ρ = 0.3–0.5) for all DiD rows, and show ρ = 0 as the sensitivity. Under the range, Q3b.3 is "can decide" (MGSM at the edge, 1.00 ≤ δ); under ρ = 0 it depends on MGSM and FLORES. Because the verdict changes, Ciro decides (OD-77).

**Old (§2.8 variance table row, fragment):**
> | Broken words, cross-language DiD of arm differences (Q3b.3) | √2 × the above: 2.8-5.7; 5.7-11.3 |

**New:**
> | Broken words, cross-language DiD of arm differences (Q3b.3) | √(2(1 − ρ)) × the above, ρ = 0.3-0.5: 2.0-4.7 (MGSM, IFEval); 4.0-9.5 (FLORES). Sensitivity ρ = 0: √2 × the above: 2.8-5.7; 5.7-11.3 |

**Old (§2.8 table row Q3b.3, fragment):**
> | 250 / 541 / 1012 | 4 | 0.50-1.00 / 0.34-0.68 / 0.50-1.00 | 0.60-1.20 / 0.41-0.81 / 0.59-1.19 | 1 | depends / can / depends |

**New:**
> | 250 / 541 / 1012 | 4 | 0.35-0.84 / 0.24-0.57 / 0.35-0.83 | 0.42-1.00 / 0.29-0.68 / 0.42-0.99 | 1 | can decide (MGSM at the edge) at ρ = 0.3-0.5; depends at ρ = 0 (OD-77) |

**Old (Q3b.3 SDE bullet):**
> - **SDE.** IFEval 0.41-0.81 (can decide); MGSM 0.60-1.20 and FLORES 0.59-1.19 (depend).

**New:**
> - **SDE.** At ρ = 0.3-0.5 (§2.8): MGSM 0.42-1.00 (can decide, at the edge), IFEval 0.29-0.68 (can decide), FLORES 0.42-0.99 (can decide). At ρ = 0 (sensitivity): IFEval 0.41-0.81 (can decide); MGSM 0.60-1.20 and FLORES 0.59-1.19 (depend). Which ρ applies is OD-77.

**Cross-file effects:** `preregistration.md` Q3b.3 row (Task 1) and `results-schema.md` (none). Task 1 must not hard-code a verdict until OD-77 is decided.

### P18 — cost totals (§0, §12.2)

**Evidence checked:** Recomputed with the model in §3. Reproduces the table's E2 quality (V2 22.4; LLaDA 45.7; Dream 129.5; Qwen 17.7; Llama 19.1; subtotal 234), E3a-1 (63.4 + 20.8 = 84), E3a-2 (155.1 and 53.0) and Q2.4's 22 h without Dream. Q2.3 with all pairs, Dream included, the AR loop check on all four benchmarks, and the 200-item MMLU and IFEval timing sets gives **80.0 h**. The table's "≈ 75" is the same model with the loop check on MGSM and FLORES only (74.8 h). Q2.4 with Dream (B ≤ 4, the LLaDA rule) adds 4.2 h, for **26.6 h**.

**Old (§0 Budget bullet, fragment):**
> the decided tier-1 scope costs about 710-760 L4-hours under the cost model in §12, against about 260-280 available [hypothesis: both numbers]. No decided item is cut here.

**New:**
> the decided tier-1 scope costs about 729-774 L4-hours under the cost model in §12 (base 721 h, plus 8 h for the E3a pilot cells; the upper end adds the FLORES+ bucket and Qwen's second route), against about 260-280 available [hypothesis: both numbers]. No decided item is cut here.

**Old (§12.2 row Q2.3, fragment):**
> | E2 timing: Q2.3 batch 1 | MGSM and FLORES all items; MMLU and IFEval 100/language | ≈ 75 |

**New:**
> | E2 timing: Q2.3 batch 1 | MGSM and FLORES all items; MMLU and IFEval 100/language; Dream k = 2, 4 (seed 0); AR through HF and through our loop on all four benchmarks | ≈ 80 |

**Old (§12.2 row Q2.4, fragment):**
> | E2 timing: Q2.4 | 2 languages × 1 bucket (MGSM); Fast-dLLM v2 cache on and off, LLaDA, two ARs | ≈ 22 (≈ 44 with the FLORES bucket) |

**New:**
> | E2 timing: Q2.4 | 2 languages × 1 bucket (MGSM); Fast-dLLM v2 cache on and off, LLaDA, Dream (B ≤ 4 at the LLaDA rule), two ARs | ≈ 27 (≈ 54 with the FLORES bucket; the bucket's cost is carried over from the earlier doubling [hypothesis]) |

**Old (§12.2 subtotal row, fragment):**
> | **E2 timing subtotal** | | **≈ 130-152** |

**New:**
> | **E2 timing subtotal** | | **≈ 140-167** (Q2.3 80 + Q2.9 28 + Q2.4 27 + Q2.6 5; upper end with the FLORES bucket; F2.3, P12, adds ≈ 19 if accepted) |

**Old (§12.2 tier-1 total row, the whole row):**
> | **Tier-1 total** (pilot, E2 quality, E2 timing, E3a-1 tier 1, E3a-2 v2 + LLaDA, E3b tier 1; no Nemotron, no optional point): 25 + 234 + 130-152 + 84 + 208 + 30, plus 8 for the E3a pilot cells and 18 if Qwen needs two routes | | **≈ 710-760** |

**New:**
> | **Tier-1 total** (pilot, E2 quality, E2 timing, E3a-1 tier 1, E3a-2 v2 + LLaDA, E3b tier 1; no Nemotron, no optional point): 25 + 234 + 140 + 84 + 208 + 30 = 721, plus 8 for the E3a pilot cells = 729; with the FLORES+ bucket (+27) and Qwen's second route (+18) = 774 | | **≈ 729-774** |

**Old (§12.2 text, fragment):**
> The tier-1 total is about 2.5× that.

**New:**
> The tier-1 total is about 2.6-2.8× that.

**Old (§12.2 text, fragment):**
> The team's budget is about 260-280 L4-hours [hypothesis: credit arithmetic, `decisions/01` §6].

**Keep** (no change).

**Cross-file effects:** `open-decisions.md` §1 OD-1 (budget), §4 X10 (save about 37 h, not about 50; the Q2.3 remainder is about 43 h) and §5 A8 ("≈ 75 hours" becomes "≈ 80"). Task 4 applies these. Also `open-decisions.md` §4 needs the F2.3 line if accepted.

### P19 — the 0.318 and the sensitivity (A7 → CM7; §12.1)

**Evidence checked:** the IFEval column of the E3a-2 Fast-dLLM v2 row is 103 h. Per cell: 1082 items × 400 output tokens × 0.176 s / 3600 = 21.2 h × (1/TPF + 1/32), so Σ over the 14 cells of (1/TPF + 1/32) = 4.88, and the mean 1/TPF is 0.318. The spec does not list per-cell TPFs, so 0.318 is traceable only through the table. Calibration target (§5 E3a-2: budget points matched to top-k k = 2, 4, 8): mean 1/k = (1/2 + 1/4 + 1/8)/3 = 0.292. Using 0.292: Fast-dLLM v2 155 → 143 h; LLaDA 53 → 49 h.

**Recommendation:** keep 155 and 53 (the conservative figure), show the derivation and the calibration target, and list the −16 h as the sensitivity (OD-78).

**Old (A7 row, fragment):**
> | A7 | Timing mode costs as much as trace mode (pessimistic). E3a-2 budget points average 1/TPF = 0.318. E3b arms cost 1.2× `co-reveal` (shortfall). |

**New:** (keep the label CM7 from P13)
> | CM7 | Timing mode costs as much as trace mode (pessimistic). E3a-2 cells: mean 1/TPF = 0.318, the value implied by the 155 h row (IFEval 103 h = 21.2 h × Σ(1/TPF + 1/32) over the 14 cells, Σ = 4.88). The calibration target (k = 2, 4, 8) gives 0.292: Fast-dLLM v2 143 h, LLaDA 49 h (−16 h in total) [derived; per-cell TPFs not listed, OD-78]. E3b arms cost 1.2× `co-reveal` (shortfall). |

**Old (A8 row, fragment, D1):**
> LLaDA time linear in B up to B = 4; 15 batches per point.

**New:**
> LLaDA and Dream time linear in B up to B = 4; 15 batches per point; B up to 64 for the AR and Fast-dLLM v2 (this reproduces the 22 h of the table without Dream) [derived, D1]. Dream's own OOM batch is unknown (OD-80).

**Sensitivity paragraph** (new; insert after the cost-model table in §12.1, before "Calculations: ..."):
> **Sensitivity** [derived, one constant at a time; base tier-1 721 h before the +8]. The per-forward constants are the spec's (V2 0.176, LLaDA 0.098, Dream 0.145 s at 316 tokens). Fast-dLLM v2 at LLaDA's 0.098 s per forward: about 605 h (−117 h; Fast-dLLM v2 is 264 h of the 721, about 37%, not the 40% written earlier). LLaDA ±25%: 686 h / 757 h. Dream ±25%: 681 h / 762 h. Dream's batch sweep at a limit of B ≤ 8 or B ≤ 16 (linear time, OOM unknown): 726 h or 736 h (OD-80). The ±25% values are illustrative, not measured.

**Cross-file effects:** `open-decisions.md` §3 OD-1 and §4 (cut options) should use these ranges. The FLORES bucket is in the upper bound only.

**Flag: the `bench plan` fallback.** See P36.

### P20 — design threats T1–T7 (R2 §3.4) [pointers]

**Evidence checked:** the seven threats are the reviewer's list (`reviews/2026-11-02-spec-claude-review.md` §3.4); `preregistration.md` does not yet contain them (checked; no matches for "threat" or "T1"). The spec's shell IDs also use "T" (T0.1, T2.1, T2.2, T3a.1…). A bare "T1" is not used by a shell, but the prefix is ambiguous.

**Naming:** keep "threat T1–T7" in the text and flag the collision to the orchestrator; if the orchestrator prefers, rename all to DT1–DT7 in both files.

**Insert (one line each, in the relevant bullet):**
- **Q2.2, Metrics bullet** (after L310): "Design threat T2: Q2.2's 'Yes' mixes three factors, so the es-en contrast of log(1 / content TPF) is co-primary (`preregistration.md`, design threats)."
- **Q2.3, after the "Validity condition" bullet** (L330): "Design threat T1: in the full-canvas pairs, Q2.3 is set by the cap; the es-en contrast mostly tracks the AR's Spanish output length (`preregistration.md`, design threats)."
- **Q2.4, Protocol bullet** (L343, end): "Design threat T3: the forced length runs past EOS for AR and block models; the share of tokens past EOS is reported (`preregistration.md`, design threats)."
- **§9, timing protocol list** (new bullet): "Design threat T4: randomize or interleave the timing order; record the clocks and the GPU temperature (`preregistration.md`, design threats)."
- **§2.6, Length and truncation bullet** (L144, end): "Design threats T5 (truncation-imbalance flag) and T6 (MMLU-ProX extraction-asymmetry flag): `preregistration.md`, design threats."
- **§2.2, FLORES+ row, Notes column** (L74): "output cut at the first newline, after stripping leading whitespace (T7) [proposed]".

**Cross-file effects:** `preregistration.md` must contain the section "Design threats" with T1–T7 (Task 1). The section number is needed for these pointers; until then "design threats" is used.

### P21 — D2: outcome labels summarised (§2.7, §2.8 rule 5)

**Evidence checked:** `decisions/02` §3: "No" is the 90% CI inside ±δ, "Reverse" is the other direction. D2 (`reviews` §1, decided): the decided rule is primary; Holm-adjusted equivalence is sensitivity only; "cannot decide at this n" is a planning label and never overrides an observed result. The spec's rule 5 ("never as 'No'") and the "Yes and No both hold" label contradict this.

**Old (§2.7 outcome bullets, four lines; each line is one bullet):**
> - **Outcome labels** (full rules in `preregistration.md` §2):
> - **Yes:** the Holm-adjusted test rejects 0 in the stated direction (the 95% CI excludes 0 on that side).
> - **No:** the 90% CI lies inside ±δ (equivalence) [decided].
> - **Reverse:** the CI excludes 0 in the other direction [decided].
> - **Inconclusive:** anything else.
> - When "Yes" and "No" both hold (a detectable effect smaller than δ), the label is "No (effect below δ)" for plan purposes [proposed: spec-writer, OD-28].

**New:**
> - **Outcome labels** [decided: Ciro, 2026-11-02, D2]: Yes, No, Reverse and Inconclusive. "No" means the 90% CI lies inside ±δ. The Holm-adjusted test decides "Yes" (see `preregistration.md` §2.2 for the test, the p-value and the precedence table). Holm-adjusted equivalence is a sensitivity analysis only. "Cannot decide at this n" is a planning label and never overrides an observed label.

**Old (§2.8, the sentence that justifies the Holm verdict):**
> the verdict uses the Holm-adjusted value, because the decision rule uses Holm.

**New:**
> the verdict uses the Holm-adjusted value as a planning label only; the decided labels are in §2.7 (D2).

**Old (§2.8 rule 5):**
> 5. A question labelled "cannot decide at this n" stays in the plan as descriptive for that benchmark; its result is reported with that label and never as "No".

**New:**
> 5. A question labelled "cannot decide at this n" stays in the plan. Its observed result gets the label the decided rule gives (§2.7); the planning label is added and never overrides that result [decided: D2, 2026-11-02].

**Cross-file effects:** `preregistration.md` §2.2 and §4 (Task 1) own the rules. OD-28 and OD-61 are reduced to sensitivity or dropped: the spec's "No (effect below δ)" label is removed by this edit. OD-29 is narrowed to a planning label (Task 4).

### P22 — D5: freeze before the pilot; human-zone default (§11.4, §2.8, Q3a.3, §13) [needs Ciro]

**Evidence checked:** D5 (`reviews` §1, decided). The E3 floor and exposure gates are measured in the pilot (§11.4, Q2.1 gate, Q3a.3 rule), so their thresholds must be frozen first. Q3a.3's human zone has no default today.

**Old (§11.4, last paragraph):**
> - It runs only after the human approves the GPU job (`AGENTS.md`).

**New:**
> - Before the pilot, `preregistration.md` with every gate threshold (OD-10, OD-33, OD-40, OD-44) is approved and frozen, and its commit SHA is written into this spec's header [decided: Ciro, 2026-11-02, D5].
> - It runs only after the human approves the GPU job (`AGENTS.md`).

**Old (Q3a.3 rule, fragment):**
> E3b runs if the point estimate ≥ 10%; it does not run if the upper 95% bound < 10%; otherwise a human decides.

**New:**
> E3b runs if the point estimate ≥ 10%; it does not run if the upper 95% bound < 10%. The human zone (point estimate < 10%, upper bound ≥ 10%) has a default: E3b runs for that model, because the gate excludes a model only when its exposure is shown to be below the threshold [proposed default; needs Ciro; OD-76].

**Old (§2.8 rule 6):**
> 6. δ is never changed after seeing pilot data (δ is decided).

**New:**
> 6. δ and every gate threshold are never changed after seeing pilot data. δ is decided; the gate thresholds are frozen before the pilot (D5).

**Old (H9, fragment):**
> Approve every [proposed] threshold and default before any main run:

**New:**
> Approve every [proposed] threshold and default before the pilot (D5); the planning values in §2.8 are recomputed after it:

**Cross-file effects:** `preregistration.md` (Task 1): the freeze SHA and the human-zone default go in §4 and §7. OD-76 (Task 4).

### P23 — D3: Q3b.1 guard in three outcomes

**Evidence checked:** D3 (`reviews` §1, decided). Recomputed: with the guard's reach unadjusted (P15), the three outcomes need only the same CI, judged against −δ.

**Old (Q3b.1, guard bullet, fragment):**
> - **Guard (non-inferiority)** [proposed operationalization: spec-writer, OD-52]: on each guard benchmark, the lower bound of the one-sided 95% CI of score(`one-per-word`) − score(`co-reveal`) is above −δ (−5 pp; −2 chrF++).

**New:**
> - **Guard (three outcomes, D3)** [decided: Ciro, 2026-11-02; operationalization proposed, OD-52]: on each guard benchmark, judged against −δ (−5 pp; −2 chrF++) with the one-sided 95% CI of score(`one-per-word`) − score(`co-reveal`): **guard passed** if the lower bound lies above −δ; **harm shown** if the upper bound lies below −δ, which blocks adoption; **not shown** otherwise (the CI straddles −δ: inconclusive on quality, with no cost claimed).

**Old (Q3b.1 "What changes" bullet, fragment):**
> *Yes with guard met:* a word-level grouping rule reduces broken words at no quality cost beyond δ; Q3b.2 decides whether that is about words. *Yes with guard failed:* fewer broken words at a quality cost; not adopted.

**New:**
> *Yes, guard passed:* a word-level grouping rule reduces broken words with no quality cost beyond δ; Q3b.2 decides whether that is about words. *Yes, harm shown:* fewer broken words at a quality cost; not adopted. *Yes, guard not shown:* the reduction is reported; the quality effect is inconclusive, and no cost is claimed.

**Cross-file effects:** `preregistration.md` Q3b.1 (Task 1) already uses "Yes, guard failed"; it must use the three outcomes.

### P24 — D4: Q3a.4 (fixed top planner, intersection-union test)

**Evidence checked:** D4 (`reviews` §1, decided). Re-selecting the top planner inside every resample makes each d_j ≥ 0 by construction (R2 M5).

**Old (Q3a.4 "Decision per level" bullet, the sentence that has the selection):**
> top planner = highest point estimate. For each other planner j, paired difference d_j = score(top) − score(j) (interpolation and selection repeated in every resample). "Unique best" if every d_j's Holm-adjusted test rejects 0; planner j is "tied within δ" if the 90% CI of d_j lies inside ±δ; otherwise "inconclusive" for j. Holm over the planners compared at that level (m ≈ 5).

**New:**
> The top planner is fixed once per level from the full sample (highest interpolated Spanish score) [decided: Ciro, 2026-11-02, D4]. Each other planner j is tested against it, one-sided, as an intersection-union test. The labels "unique best", "tied within δ" and "inconclusive" follow `preregistration.md` Q3a.4. The selection is not repeated inside the resamples.

**Cross-file effects:** `preregistration.md` Q3a.4 (Task 1). N1 (P35) applies the same reasoning to Q3a.5.

### P25 — Peng et al. are not the same pair (Q2.4)

**Evidence checked:** 2510.18480, read in the PDF: the experimental setup (§4.2, before §4.2.2): "LLaDA-8B-Instruct (DLM) ... LLaMA-3.1-8B-Instruct (AR) ... Fast-dLLM v2-7B (block diffusion)"; a "single NVIDIA A800 (80 GB) using FP16 precision". §5.3.2, p. 13: block diffusion with "+parallel" is ahead of AR "when the batch size is small (e.g., batch size of 2 for 5-shot and batch size of 4 for 0-shot)". The block model is the same as ours; the AR partner is not (ours: Qwen2.5-7B-Instruct, on an L4 in bf16).

**Old (Q2.4 expectations, fragment):**
> Peng et al. report block diffusion with "+parallel" ahead of AR only up to batch 2 (5-shot) or 4 (0-shot) [sourced: 2510.18480 §5.3, p. 13, read in the PDF];

**New:**
> Peng et al. report block diffusion (Fast-dLLM v2-7B, "+parallel") ahead of their AR partner, LLaMA-3.1-8B-Instruct, only up to batch 2 (5-shot) or 4 (0-shot) [sourced: 2510.18480 §5.3.2, p. 13, read in the PDF; their hardware is one A800 80 GB, FP16];

**Old (Q2.4 "What changes" bullet, fragment):**
> If Fast-dLLM v2 with sub-block cache stays ahead up to its OOM batch, that supports the Fast-dLLM v2 report over Peng's on the same pair; if not, the reverse. Either way it is one GPU and one engine (§17).

**New:**
> Fast-dLLM v2 is Peng's block model, but not the same pair: Peng pairs it with LLaMA-3.1-8B-Instruct, on an A800 in FP16; we pair it with Qwen2.5-7B-Instruct, on an L4 in bf16. If Fast-dLLM v2 with sub-block cache stays ahead of Qwen2.5-7B up to its OOM batch, or crosses earlier, neither result settles a conflict between the two papers, because the AR partner, the hardware and the precision all differ. It is one GPU and one engine (§17).

**Cross-file effects:** `decisions/04` §7 ("Settling the published Fast-dLLM v2 vs Peng batch-crossover conflict on the same pair") repeats the error. It is not a spec file; the orchestrator should correct it.

### P26 — Kim et al. and the batch-scaling expectation (Q2.4)

**Evidence checked:** 2510.04146 §3.4–3.5, Fig. 4 (read in the PDF): block-wise DLM "with approximate KV caching ... we adopt the LLaDA variant (dual cache)"; for "a batch size B", throughput "plateaus around 8" at L_p = 128; "We omit the naive DLM, as prior work shows it does not benefit from batching due to its consistently compute-bound bidirectional full attention". Peng §5.1.2 (read): DLM throughput "remains consistent across different batch sizes".

**Old (Q2.4 expectations, fragment):**
> Kim et al. report LLaDA throughput stops growing with batch (reported by agent, unverified).

**New:**
> Kim et al. (2510.04146 §3.5, Fig. 4, read in the PDF) measure block-wise decoding with dual cache, which plateaus near batch 8 at prompt length 128. That is not our setting: our LLaDA and Dream have no cache and no blocks. Their naive, no-block DLM is left out of the batch study because prior work finds it gains nothing from batching (their reference [33]). Peng et al. §5.1.2 report LLaDA's throughput flat across batch sizes 1–64 until out-of-memory [sourced, read in the PDF]. Both support a flat throughput for our full-canvas models.

**Cross-file effects:** `literature/README.md` (not a spec file) may carry the agent's version; the orchestrator should check.

### P27 — DUS and SetCommit do not measure broken words (Q3b.2)

**Evidence checked:**
- 2506.19037 (DUS), Table 11, read in the PDF: "Spatial pattern produced by each planner on LLaDA-8B-Base": average pairwise distance and percentage of isolated tokens. No words, no broken words.
- 2610.31120 (SetCommit), §3.2 and Fig. 3, read in the PDF: "Dispersed, posterior-mass-matched, and confidence-stratified rules gain 4.27, 3.33, and 3.54 pp over clustered top-k" on GSM8K accuracy, 240 prompts. Not broken words.
- `decisions/01` Q3b.2 (decided text) says "the known adjacency effect (DUS 2506.19037 Table 11; SetCommit 2610.31120 Fig. 3)". That is a factual overreach; the spec corrects it, as the brief asks.

**Old (Q3b.2 outcomes, fragment):**
> *No (adjacency)* if the first contrast's 90% CI lies inside ±1, which is the known adjacency effect (DUS 2506.19037 Table 11; SetCommit 2610.31120 Fig. 3; reported by agent, unverified);

**New:**
> *No (adjacency)* if the first contrast's 90% CI lies inside ±1. This is the hypothesis that the reduction comes from separating adjacent pieces. The adjacency-based planners DUS (2506.19037) and SetCommit (2610.31120) are built on that idea, but neither measures broken words: DUS Table 11 measures spacing on LLaDA-8B-Base, and SetCommit Fig. 3 measures GSM8K accuracy [sourced, read in the PDFs];

**Cross-file effects:** `decisions/01` Q3b.2 needs the same correction (Task 4 or the orchestrator). The decision itself is unchanged.

### P28 — threshold numbers (§2.5, §17)

**Evidence checked:** 2512.09106, Table 4 (BL = 256, GSM8K), read in the PDF by raw text extraction (page 39): Random 19.5 (NFE 8), 30.6 (16), 39.8 (32), 47.3 (64), 48.9 (128), 51.6 (256); Fast-dLLM 19.6 (11.0), 32.2 (15.8), 37.2 (22.5), **38.7 (32.1)**, 35.9 (44.5), 33.8 (60.8), 33.0 (91.8), 33.6 (256). Table 2 (BL = 32, GSM8K, page 37/38): Fast-dLLM 79.7 at NFE 82.2. §1 text: outside the semi-AR regime, confidence heuristics "can degrade below that of a random unmasking". The layout-garbled extraction in `decisions/03` is correct on these numbers; the "collapses" word is not.

**Old (§2.5 table row, fragment):**
> no under pure diffusion (it collapses, `decisions/03` §4)

**New:**
> no under pure diffusion (Jazbec et al. 2512.09106, Table 4, BL = 256, GSM8K: the threshold peaks at 38.7% at NFE 32.1; Random reaches 39.8% at NFE 32 and 51.6% at NFE 256 [sourced, read in the PDF]; `decisions/03` §4 called this a collapse)

**Old (§17 row, fragment):**
> Adaptive count rules under LLaDA's pure diffusion: Fast-dLLM threshold at block length 256 peaks at 38.7% on GSM8K while random unmasking reaches 51.6% [sourced: 2512.09106 Table 4, read in the PDF text, table layout garbled]

**New:**
> Adaptive count rules under LLaDA's pure diffusion: Fast-dLLM threshold at block length 256 peaks at 38.7% on GSM8K (at 32 forward passes), while random unmasking reaches 39.8% at 32 passes and 51.6% at 256 [sourced: 2512.09106 Table 4, read by raw text extraction, page 39]

**Cross-file effects:** none.

### P29 — Nemotron (§17)

**Evidence checked:** keyword search on 2607.05722 (`pdftotext -layout`, case-insensitive): 0 hits for "Spanish". "Multilingual" appears only as a row in speed tables by category (layout text lines near 640 and 1066), not as an accuracy benchmark or a language list. [measured: this session; keyword search, not a full read].

**Old (§17 last row):**
> | Nemotron's Spanish ability is unreported | Q2.8 compares modes within Nemotron, so a weak Spanish level affects both modes [hypothesis]. |

**New:**
> | Nemotron's Spanish ability is not reported in its paper: a keyword search of 2607.05722 finds no "Spanish"; "multilingual" appears only as a speed-benchmark category [measured: `pdftotext -layout` and grep, this session; a keyword search, not a full read] | Q2.8 compares modes within Nemotron, so a weak Spanish level affects both modes [hypothesis]. |

**Cross-file effects:** the search label goes into `paper-numbers-check.md` (Task 4 or the orchestrator).

### P30 — vault content labelled [sourced] (§2.1, §3, Q0.1, §6)

**Evidence checked:** `grep` of `spec-final/spec.md` for "[sourced" with "vault": two occurrences, L260 and L496 (both cite `vault/50-maps/open-questions.md`). The mask-reveal fact (L496) is in the code: `src/dllm_planners/decoding/types.py:107–113`. A position is valid only while masked, and a reveal writes a token id; until then its final token is unknown. L107 is the docstring "A position is valid if it is currently masked", L112–113 the refusal to reveal the mask id.

**Old (L260, fragment):**
> Dream has no fast tokenizer [sourced: `vault/50-maps/open-questions.md`, "Estrategia de frontera de palabra"]

**New:**
> Dream has no fast tokenizer [reported by the vault note `vault/50-maps/open-questions.md`, "Estrategia de frontera de palabra"; not checked by us]

**Old (L496, fragment):**
> At a masked position only a prediction exists, not a final token [sourced: `vault/50-maps/open-questions.md`, "Estrategia de frontera de palabra"].

**New:**
> At a masked position only a prediction exists, not a final token [sourced: `src/dllm_planners/decoding/types.py:107-113`: a position is valid only while masked, and a reveal writes a token id].

**Cross-file effects:** `preregistration.md` L189 cites the mask-id refusal; Task 1 may use the same source.

### P31 — under-claims that can be sourced (§2.1, §17)

**Evidence checked:**
- LLaDA App. B.4 (read in the PDF): pure diffusion gives "extremely short generations" because of EOS padding in SFT; the EOS confidence is set to zero "for HumanEval, MBPP, GSM8K, Math, and GPQA".
- LLaDA App. B.6 (read): pure diffusion with low-confidence remasking; "For LLaDA Instruct, the number of sampling steps is set equal to the answer length" (3 for MMLU and HellaSwag, 64 for GPQA, 256 for MBPP and MMLU-Pro, 512 for HumanEval, GSM8K, Math and ARC-C). The EOS zeroing list is the same five benchmarks; MMLU-Pro and ARC-C are not in it.
- 2509.26328 §4.1 (read): "We conduct adaptation experiments on the Qwen-2.5 1.5B and 7B Instruct models, tuning them into the Block Diffusion LLM configuration", with the LLaMA-Nemotron post-training dataset. §4.2 (read): "we adopt a confidence-based parallel decoding strategy ... with a threshold of 0.9". Their control "Qwen2.5-7B-Nemo-FT" is a row of a results table in §4.2 (read in the PDF).

**Old (§2.1 EOS bullet, fragment):**
> on for MGSM (math); off for MMLU-ProX (multiple choice); no source exists for FLORES, so the pilot decides there (rule in `preregistration.md` §7, OD-18). IFEval is not run on LLaDA.

**New:**
> on for MGSM (math); off for MMLU-ProX (multiple choice); no source exists for FLORES, so the pilot decides there (rule in `preregistration.md` §7, OD-18). IFEval is not run on LLaDA. Source: LLaDA App. B.4 and B.6 [sourced, read in the PDF]: the authors zero the EOS confidence for HumanEval, MBPP, GSM8K, MATH and GPQA, and do not for MMLU-Pro or ARC-C.

**Old (§2.1 V2 row, fragment):**
> `threshold` τ = 0.9 only in E2 [decided: Ciro, 2026-11-02] | τ = 0.9 [decided] |

**New:**
> `threshold` τ = 0.9 only in E2 [decided: Ciro, 2026-11-02] | τ = 0.9 [decided; the setting the authors adopt, 2509.26328 §4.2] |

**Old (§17 row 1, fragment):**
> Fast-dLLM v2 adds extra SFT data over Qwen2.5-Instruct (the authors' control Nemo-FT is not published); Dream is the same base with different post-training; LLaDA is trained from scratch with its own tokenizer [reported by agent, unverified]

**New:**
> Fast-dLLM v2 converts Qwen2.5-Instruct with the LLaMA-Nemotron post-training dataset [sourced: 2509.26328 §4.1, read in the PDF]; their control "Qwen2.5-7B-Nemo-FT" is a row of a results table in §4.2 [sourced, read in the PDF]; Dream is the same base with different post-training; LLaDA is trained from scratch with its own tokenizer [reported by agent, unverified]

**Cross-file effects:** none.

### P32 — FLORES+ split sizes (§8.3)

**Evidence checked:** `vault/10-research/investigations/2026-10-31-bilingual-benchmarks.md`, table row 4: "dev 997, devtest 1012". No Hub check (gated; not done). `decisions/04` §4 says "unknown until access is granted".

**Old (§8.3 FLORES row, fragment):**
> | unknown until access is granted |

**New:**
> | dev 997, devtest 1012 [reported: vault note `2026-10-31-bilingual-benchmarks.md`, row 4; not checked against the Hub; confirmed only after access is granted] |

**Cross-file effects:** `open-decisions.md` OD-11 uses "FLORES+ dev (997)" as a pilot split; that is consistent with this label.

### P33 — line numbers (§7, §9, §12.1)

**Evidence checked:** `src/dllm_planners/trace/manifest.py:79` and `:87`: `"gpu_exclusive": None` at line 87 (the spec says 88). `src/dllm_planners/bench/plan.py:13–14`: "An autoregressive cell has no fallback constant (none was measured, and none is invented)". `src/dllm_planners/speed/ar.py`: warmup 314–318, OOM 337, p50/p90 344, peak memory 347, `run_ladder` at 351.

**Old (§7 Hardware row, fragment):**
> reported by the audit, `manifest.py:88`, agent, unverified

**New:**
> reported by the audit, `manifest.py:87`, agent, unverified

**Old (§12.1 text, fragment):**
> there is no AR constant ("none was measured, and none is invented") [sourced: same file].

**New:**
> there is no AR constant ("none was measured, and none is invented") [sourced: `src/dllm_planners/bench/plan.py:13-14`].

**Old (§9 AR timing bullet, fragment):**
> [sourced: `speed/ar.py:41-52, 169-197, 314-347`]

**New:**
> [sourced: `speed/ar.py:41-52, 169-197, 314-347`; the batch ladder is `run_ladder` at `speed/ar.py:351`]

**Cross-file effects:** `paper-numbers-check.md` and `results-schema.md` may cite the old lines; Task 2 checks.

### P34 — planner naming (§2.5, §2.1; OD-75) [needs Ciro]

**Evidence checked:**
- `count.py:21` `TopK.name = "top-k"` (fixed k per step); `count.py:58` `ScheduledTopK.name = "top-k-schedule"` (MDLM linear schedule per block); `count.py:164` `DreamScheduledTopK.name = "top-k-schedule-dream"`; `planner.py:79–98` maps the names; `count.py:38–46` says `TopK` breaks ties to the lowest index and `ScheduledTopK` reproduces the sampler's `torch.topk` ties.
- ADR-0001 count table: `top-k`, "LLaDA: k = L/N fijo". So the ADR's `top-k` is the LLaDA schedule, which the code calls `top-k-schedule`; the code's `top-k` is fixed k.
- ADR-0001 grouping table: `co-reveal`, `one-per-word`, `word-serial`, `word-gated`, `random-paced`. "Contiguous prefix" is not among them.
- Family mapping (AGENTS.md: unverified until checked against the paper): **DUS** is a count rule (EB or CB) plus a dilated-spacing post-filter (2506.19037, read: "DUS spacing applied as a post-filter on EB or CB selections"). The reviewer's "DUS holds" is confirmed. **PARD** unmasks a contiguous run from the left of positions that pass the threshold (2607.24306 §3). It co-reveals adjacent positions with a left-to-right restriction. The restriction is not an ADR-0001 grouping family, so PARD gets no grouping family here. The reviewer's "PARD does not hold" is right for the family label, but the mechanism is "co-reveal with a prefix restriction". **SetCommit** is coordinated set selection (2610.31120 §3.2); its dispersed rule is anti-adjacency-like, but the family mapping is unverified and stays so.
- The ordering score (confidence, low-confidence, entropy, random) is a third axis; `top-k, random order` changes only the ordering.

**New naming bullet** (insert in §2.5 after the bullet at L116 "At the frozen commit the only grouping rule is `CoReveal` ..."):
> - **Naming (OD-75).** A planner is a count rule × a grouping rule (ADR-0001). The ordering score (confidence, low-confidence, entropy, random) is a third axis, listed per model in §2.1. Harness cell names are not ADR names. `top-k` in this spec means a fixed k per step (code `TopK`, `count.py:21`). `top-k-schedule` and `top-k-schedule-dream` are the LLaDA and Dream step schedules (`ScheduledTopK`, `count.py:58`; `DreamScheduledTopK`, `count.py:164`); ADR-0001's `top-k` row describes the LLaDA schedule. Whether the two give the same k per step for LLaDA's cells was not checked. The family mapping of DUS, SetCommit and PARD is [unverified per AGENTS.md]: DUS is count plus a dilated-spacing post-filter (2506.19037); PARD is a threshold on a contiguous left prefix, with no ADR-0001 family (2607.24306 §3); SetCommit is a coordinated selection (2610.31120 §3.2).

**Old (§2.5 row, the table row for DUS and SetCommit left as is).** No edit to the table rows except P4 (PARD).

**Cross-file effects:** OD-75 (Task 4, §5). ADR-0001 is provisional; a naming change needs a new ADR, which only a human creates (AGENTS.md).

### P35 — N1: Q3a.5 selects the planners inside each resample [flag; needs Ciro]

**Evidence checked:** Q3a.5 (L473): "both selections are repeated inside every bootstrap resample, so R ≥ 0 by construction". The "carries over" test uses the 95th percentile of R and "does not carry over" the 5th percentile. R ≥ 0 in every resample means the 5th percentile is ≥ 0 by construction. This is the same construction D4 removes from Q3a.4. Under a true tie, the selections differ in some resamples, so R > 0 there; the "does not carry over" condition (5th percentile > 0 and point estimate ≥ δ) is then harder to reach, which is conservative. The construction is still not what the decision describes.

**Proposal:** no edit in this spec. Ciro should decide whether Q3a.5 uses fixed selections from the full sample, as D4 does for Q3a.4 (OD-82).

### P36 — N2: `bench.py plan` fallback is a different cost model [flag]

**Evidence checked:** `src/dllm_planners/bench/plan.py:247–251`: `work = cfg.steps if cfg.steps is not None else cfg.max_new_tokens`, and `fallback = base × work / 256`. Threshold cells have no `steps` (`runs/config.py:40`, `steps: int | None = None`), so the fallback charges one forward per token: the Fast-dLLM v2 constant of 45 s is applied as 45 × 512/256 = 90 s per MGSM item. The spec's cost model (§12.1, A3/CM3) uses TPF 2.5 for the same cell: about 19 s per MGSM item. Both use 0.176 s per forward. So `bench.py plan` will overestimate the threshold cells by about 2.5× until measured history exists.

**Proposal:** no edit in this spec (it is a code behaviour, not a spec claim). §10 or §12 should say that the `bench plan` estimate for threshold cells is an upper bound, and the cost in §12 is the TPF model (OD-81). The pilot's measured wall times replace both.

---

## 3. Cost model used for every changed hour

Reconstructed from §12.1 (per-forward times at a reference of 316 tokens; LLaDA and Dream scale with prompt + cap; Fast-dLLM v2 forwards = out / 2.5 + out / 32; AR = out × 0.060 (Qwen) or 0.065 (Llama) s). Items: MGSM 500, FLORES 2024, MMLU 1176, IFEval 1082 (full n, both languages); timing sets: MMLU and IFEval 200 each.

| Component | Formula | Hours |
|---|---|---|
| E2 quality, V2 / LLaDA / Dream / Qwen / Llama | as §12.2 rows | 22.4 / 45.7 / 129.5 / 17.7 / 19.1 (subtotal 234.4) |
| Q2.3, Fast-dLLM v2 | MGSM 500 × 19.0 s + FLO 2024 × 3.4 s + MMLU 200 × 26.7 s + IFE 200 × 30.4 s | 7.7 |
| Q2.3, LLaDA k = 2, 4 | per item: 256 × per-fwd (k=2) and 128 × per-fwd (k=4); prompt 1.15× | 19.3 |
| Q2.3, Dream k = 2, 4 (seed 0) | per item: 256 × 0.282 (MGSM) etc. | 27.5 |
| Q2.3, AR (HF + our loop, all four) | Qwen 12.2 + Llama 13.2 | 25.4 |
| **Q2.3 total** | | **80.0** (74.8 with the loop check on MGSM and FLORES only, the old ≈ 75) |
| X10 (100 items per language on MGSM and FLORES) | 80.0 − 43.0 | **saves 37.0** |
| Q2.4 without Dream | AR 4.7 + V2 14.8 + LLaDA 2.9 (A8 rule, B up to 64 for AR and V2, B ≤ 4 for LLaDA) | 22.4 (reproduces the 22 h) |
| Q2.4 Dream (B ≤ 4, LLaDA rule) | 2 languages × 15 runs × 256 × 0.282 s × (1 + 2 + 4) | 4.2 |
| Q2.4 Dream, sensitivity | B ≤ 8: 9.0; B ≤ 16: 18.7 | (OD-80) |
| **Q2.4 total** | | **26.6** |
| Q2.9, Q2.6 | unchanged from §12.2 | 28; 5 |
| **E2 timing subtotal** | 80.0 + 28 + 26.6 + 5 | **139.6 (≈ 140); 167 with the FLORES bucket** |
| E3a-1 tier 1 | V2 63.4 + LLaDA k = 1, 8 20.8 | 84.3 |
| E3a-2 tier 1 | V2 155.1 (mean 1/TPF 0.318); LLaDA 53.0 | 208.1 (calibrated 0.292: 143.4 + 48.6 = 192) |
| E3b tier 1 | unchanged | 30 |
| Pilot | unchanged | 25 |
| **Tier-1 base** | 25 + 234.4 + 139.6 + 84.3 + 208.1 + 30 | **721.4** |
| + E3a pilot cells / FLORES bucket / Qwen second route | 8 / 27 / 18 | **729 (lower) to 774 (upper)** |

Sensitivity (one at a time; base 721): V2 at 0.098 s per forward → 604.5 (−117); LLaDA ×0.75 → 685.9, ×1.25 → 756.8; Dream ×0.75 → 681.0, ×1.25 → 761.7. Fast-dLLM v2 share of the base: 263.5 / 721.4 = 36.5%.

Not checked: the E2 quality, Q2.3 and Q2.4 formulas were reproduced to the table's figures; the Q2.9 and Q2.6 rows and the E3b row were not recomputed (kept as in §12.2).

## 4. SDE formulas used

- Holm form: SDE = (z₁₋α/(2m) + z₀.₈₀) × SD / √n, with α = 0.05 (two-sided); reproduced the spec's Q2.1 MMLU row (5.6–9.3 pp).
- One-sided, unadjusted reach (guard, P15): (z₀.₉₅ + z₀.₈₀) × SD / √n = 2.487 × SE.
- Q2.4 with t: (t₀.₉₇₅,₁₈ + t₀.₈₀,₁₈) × SE of the log ratio = 2.96 × 0.00894 (CV 2%) and × 0.0224 (CV 5%); exp − 1 → 2.7% and 6.9%.
- Q3b.3: SD = √(2(1 − ρ)) × within-language SD; with ρ = 0.3–0.5 the factor is 1.00–1.18.
- Q2.8 at ρ = 0: SD = √(2 p_d) with p_d = 0.15–0.30.
- The reviewer's "Q2.9 equivalence reach" is in `preregistration.md` (not in the spec): (z₀.₉₅ + z₀.₉₀) × SE with m = 1 on the log scale gives 0.0585–0.146, i.e. 6.0–15.8%. `preregistration.md` says 6–15%.

## 5. Text for Task 4 (`open-decisions.md`)

New IDs continue after OD-67. If another task takes these numbers, Task 4 renumbers. Status labels as in the spec.

| ID | Item | Status | Decides | Anchor |
|---|---|---|---|---|
| OD-68 | Dream timing seed for Q2.3 and Q2.4: seed 0 only (argument in the code), or two seeds | [proposed]; needs Ciro (narrows a decided "2 seeds") | timing cost of Dream (about 2× for the Dream timing rows) | §2.1 DR row, Q2.3 |
| OD-69 | Fast-dLLM v2 primary timing point for Q2.3: sub-block cache off (`V2-t0.9`) or on (`V2-t0.9-sbc`) | [proposed] | which timing point Q2.3 reports; both are in Q2.4 | Q2.3, §2.1 |
| OD-70 | LLaDA E3a-2 (factor, EB, DUS; 53 h) "if budget allows" | [proposed: `decisions/03` §1, unlabelled] | whether those 9 cells run | §5 E3a-2 |
| OD-71 | Porting the Fast-dLLM v1 KV cache to LLaDA and Dream: out of scope | [proposed: `decisions/03` §2, unlabelled] | whether the timing of the two full-canvas models is cached | §16 |
| OD-72 | E3 tiers: Dream and Nemotron tier 2 | [proposed: `decisions/03` §1, unlabelled] | which models enter E3 beyond tier 1 | §2.1, §5 |
| OD-73 | Excluded models: LLaDA-1.5, LLaDA2.x-mini, DiffusionGemma, DreamReasoner-8B, dParallel, SDAR 1.7B/4B, LLaDA-MoE [proposed]; SDAR-8B-Chat [decided] | [proposed] | scope of the model set | §2.1 |
| OD-74 | Optional HF continuous-batching AR curve in Q2.4 (labelled engine ceiling); not costed | [proposed, optional]; if run, needs Ciro | an extra AR curve | Q2.5 |
| OD-75 | Planner naming: `top-k` (ADR-0001, LLaDA schedule) vs `TopK` (fixed k) vs `top-k-schedule` (harness); ordering score as third axis; family mapping of DUS, SetCommit, PARD (PARD: threshold on a contiguous left prefix, no ADR family) | [open; needs a human; an ADR only if a human agrees] | naming in the spec and results | §2.1, §2.5 |
| OD-76 | Q3a.3 exposure gate, human zone default: E3b runs unless the upper 95% bound is below 10% | [proposed default; needs Ciro] | whether E3b runs in the zone | Q3a.3 |
| OD-77 | ρ for the planning SDE of DiD rows: 0.3–0.5 (stated) or 0 (conservative). Changes Q3b.3 (can decide vs depends) and Q2.8 MMLU (depends vs cannot) | [proposed]; needs Ciro | planning verdicts before the pilot | §2.8 |
| OD-78 | E3a-2 budget calibration: mean 1/TPF 0.318 (implied) or 0.292 (k = 2, 4, 8 target); −16 h | [proposed] | E3a-2 cost | §12.1 CM7 |
| OD-79 | F2.3 forced-length timing (128/256/512, batch 1): ≈ 19 h at 100 items per language, ≈ 10 h at 50; the 512 point overlaps Q2.4 | [proposed]; needs Ciro | whether F2.3 is in the budget | §12.2, shells F2.3 |
| OD-80 | Dream batch sweep: OOM batch unknown; cost 4.2 h (B ≤ 4), 9.0 (B ≤ 8), 18.7 (B ≤ 16) at the LLaDA linear rule | [proposed] | Dream's Q2.4 cost | Q2.4, §12.2 |
| OD-81 | `bench plan` fallback charges threshold cells one forward per token (≈ 2.5× the TPF cost model) | [flag; a code issue for the pilot] | whether bench estimates are used for the budget | §10, §12.1 |
| OD-82 | Q3a.5 regret selects the planners in each resample (R ≥ 0 by construction); D4's fix may apply | [flag; needs Ciro] | the "carries over" rule | Q3a.5 |
| OD-83 | Guard reach: one-sided and unadjusted (2.4–4.1 pp IFEval) or Holm-adjusted (m = 4) | [proposed]; needs Ciro | guard verdicts | Q3b.1, §2.8 |

Also for Task 4: X10 (open-decisions §4) should read "≈ 37 h saving; 43 h remaining", and A8 (open-decisions §5) "≈ 80 hours". OD-1 should use 729–774 h. OD-29 is narrowed to a planning label after D2.

## 6. Pointers for Task 1 (`preregistration.md`) and Task 2 (`results-schema.md`)

- **Task 1:** guard reach values (P15); Q2.3 FLORES n−50 3.4–7.0 (P16); Q2.4 t-based 2.7–6.9 (P16); Q2.8 ρ = 0 row (P16); Q2.9 equivalence reach 6.0–15.8% (the preregistration says 6–15%); Q3b.3 ρ-consistent values (P17); D3 three guard outcomes (P23); D4 fixed top planner and IUT (P24); D2 labels and the boundary wording (P14, P21); D5 freeze SHA and human-zone default (P22); design threats T1–T7 section (P20); Q3a.5 (P35, flag).
- **Task 2:** the batch sweep in `shells.md` F2.2 includes Dream (P2); the `engine` column, the `row_id` grain and the other schema items are not from this spec; `results-schema.md` has no changes from this task beyond the Dream rows and the F2.3 timing rows if accepted.

## 7. Could not check

- The Qwen default system prompt's effect on the AR's outputs: taken from `ARCHITECTURE.md` line 99 only; not measured.
- Fast-dLLM v2 Fig. 4 and Table 1 numbers were not re-read beyond the text cited.
- Kim et al.'s batch numbers come from the text and Fig. 4 description; the figure itself was not viewed.
- Jazbec Table 4: the Random row is read from raw text extraction (page 39), not from the figure.
- LLaDA Table 8 is garbled in the text layer; not used.
- The FLORES+ 997 / 1012 split sizes: not checked on the Hub (gated).
- The Dream "same base" and LLaDA "trained from scratch" claims: not checked in the PDFs in the folder.
- Whether LLaDA's and Qwen's `top-k` / `top-k-schedule` cells give the same k per step (`linear_transfer_schedule` not read).
- The DFlash nuance in Uno: read from the `pdftotext` text, lines 781–786 (baselines); the wording of `decisions/01` (D6) is kept as decided.
- `decisions/04` §7 and `literature/README.md` repeat the Peng "same pair" error; those files are outside this task and need the orchestrator.
- `shells.md`, `paper-numbers-check.md`, `results-schema.md` and `open-decisions.md` were not edited; cross-file effects are listed only.
- The cost recomputation is a reconstruction of §12.1's formulas, which reproduced the table's E2, E3 and Q2.4 figures. The recomputed tier-1 numbers are as good as those constants (all are [hypothesis] in the spec).
