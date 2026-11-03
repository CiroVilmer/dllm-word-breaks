# Task 5: paper numbers and deviation log (proposal)

**Files covered:** `spec-final/paper-numbers-check.md`, `spec-final/deviation-log.md`. Nothing in `spec-final/` was edited; this file is the only one written.

**Review IDs handled:** R3 rows 41, 38, 39, 13, 40, 45, 46, 49, 5, 9 and C1; the Jazbec Table 4 claim (row 12, which R3 confirmed); review §3.5 labels and missing rows; R1 items in §3.5; review §4 unchecked rows 16–37, 42–61 and C2; the §3.1 deviation-log bullet; the revision-log header; the eight Part 1 rows of `prompt.md` §3.5.

**Status:** every verdict here is an agent check by Task 5 (2026-11-02). No human has checked these sources. The "Checked by (human)" and "Result" columns stay empty for the human step (H8).

**Method:**
- PDFs converted with `pdftotext -layout` (all 84 in `literature/pdfs/`; arXiv stamps checked for all 84).
- Garbled tables confirmed on rendered pages: 2509.26328 p. 6 (Fig. 4), 2607.05722 p. 11 (Table 5), 2502.09992 p. 24 (Table 8), 2512.09106 p. 39 (Table 4), 2506.19037 p. 15 (Table 11).
- Vault PDFs in `vault/90-attachments/` (`main_idea.pdf`, `extension_fastdllm.pdf`).
- Repo code under `src/dllm_planners/`, `configs/`, `datasets/`, `results/h001-smoke/`.
- Renders and text dumps are in the scratchpad, not in the repo.

---

## 1. Changes

| # | Review ID | Verdict | Priority | Needs Ciro? | Summary |
|---|---|---|---|---|---|
| P1 | R3 row 41 | modify | A | no | LLaDA is in 73 of 84 PDFs (case-insensitive) and 69 with the exact string, not 64. |
| P2 | R3 row 38 | modify | A | no | dInfer's 10× comes from algorithmic and system changes together; the paper does not separate them. |
| P3 | R3 row 39 | modify | A | no | Uno does not say a dLLM "must beat" a speculative AR; it says practical speed should be measured at realistic batch sizes. |
| P4 | R3 row 13 | modify | A | no | Fayyaz et al.: English is only the source in their 25-language run; they do generate English (WMT23 de→en). |
| P5 | R3 row 40 | modify | A | no | Kim et al.: block-wise LLaDA with dual cache plateaus near batch 8 at prompt length 128; "stops growing" overstates it, and the setting is not ours. |
| P6 | R3 row 45 | modify | A | no | DUS Table 11 and SetCommit Fig. 3 measure spacing and GSM8K accuracy, not broken words. |
| P7 | R3 row 46 | modify | A | no | ParallelBench result is in §6 (not §5) and is about ordering; 2608.25505 §6.2–6.3 is the stronger source. |
| P8 | R3 row 49 | modify | B | no | Entropy-Valley compares reveal orders on En→Zh with the length fixed; "only" is a search result, not a check. |
| P9 | R3 row 5 | modify | A | no | Peng et al.'s sentence is hedged ("e.g."); their block model is Fast-dLLM v2-7B against LLaMA3.1-8B-Instruct, not our pair. |
| P10 | R3 row 9 | modify | B | no | Fig. 4 labels sit on the accuracy curve with no unit; "tokens per forward" is a hypothesis. R3's concern is narrowed, not rejected. |
| P11 | R3 C1 | accept | B | no | Nemotron Table 5 confirmed on the rendered page: AR mode 63.61 at TPF 1.00; diffusion mode 63.18 at TPF 2.57. |
| P12 | R3 (Jazbec Table 4) | modify | B | no | Row 12's source is Jazbec et al. (2512.09106) Table 4; the name is missing from the row. |
| P13 | Task 5 | modify | B | no | Row 8: the model size behind Fig. 4 is not stated. |
| P14 | Task 5 (review §4: C2, C3) | modify | B | no | Row 11: App. B.4 and B.6 list HumanEval among the EOS-zero tasks; `logits_eos_inf` is EVAL.md only. C2: Table 8's block-32 vs pure-diffusion results added. |
| P15 | review §4 | accept | B | no | Read-in-source values and locations for rows 1–7, 10, 14–16 (all checked; see §3). |
| P16 | review §4 | accept | B | no | Verdicts for rows 16–37 (§3). |
| P17 | review §4 | accept | B | no | Verdicts for rows 42–61 (§3). Row 43 gets the OOV-proxy caveat; rows 50–54 are keyword-level only. |
| P18 | review §4; Task 5 | modify | A | no | Row 48: Fast-dLLM v2's Nemo-FT control results are published (Table 1); only checkpoints are not. |
| P19 | Task 5 (new) | accept | A | **yes** | Row 33: the project's measured LLaDA tokens per word (1.771 es, 1.073 en) conflict with `decisions/04` §2 (1.92, 1.26). |
| P20 | review §4 (C1–C5) | accept | B | no | Section 2 verdicts: C1–C5 checked; C1 confirmed. |
| P21 | brief | accept | B | no | Table format: a "Read in source" value per row, plus two agent-check columns labelled as agent checks. |
| P22 | review §3.5, R1; brief | accept | A (rows 62–63), B (rest) | no | Rows 62–73 added (§4): 49.1% vs 5.4%, FLORES 1012/997, lm-eval names and FLORES prompt, ~200 prompts, 50 prompts, weight sizes, Llama-3.1 size, Dream `<|mask|>` error, planner applicability, variance draft, PARD. |
| P23 | brief; review §3.1 | modify | A | **yes** | Part 1, Claude run configuration row: isolation was incomplete; the run had two attempts. |
| P24 | prompt §3.5 (Dream) | modify | A | **yes** | Part 1, Dream row: the harness also applies top-k 50 (OD-14, not decided). |
| P25 | prompt §3.5 (LLaDA) | modify | A | **yes** | Part 1, LLaDA row: the pure-diffusion choice is the authors' scoring setting, not evidence of better results on our tasks (Table 8). Decision unchanged. |
| P26 | prompt §3.5 (Q2.9 and operating points) | modify | B | no | Part 1, operating-point row: LLaDA's one-token-per-step source is App. B.6 (read in the PDF), not "reported by agent". |
| P27 | prompt §3.5 (AR partner) | modify | B | no | Part 1, AR-partner row: the ~16 GB figure is marked as reported by agent. |
| P28 | brief | accept | A | no | Revision-log section header and columns, placed before Part 1 (§5). The orchestrator writes its rows. |
| P29 | prompt §3.5 | accept | B | no | Part 1 rows 9, 10, 11, 15, 17, 18 read correctly against the decisions as they stand; no change. |

**Counts:** 29 changes. Verdicts: 19 modify, 10 accept, 0 reject. Priority A: 15. Needs Ciro: 4 (P19, P23, P24, P25).

**Rejected findings:** none. R3's row 9 point is narrowed to "unit not stated, placement unknown", because the spec sentence is correct as far as it goes. R3's row 13 point is confirmed, though the review's suggested wording needs one more clause (WMT23 de→en).

---

## 2. Per-change evidence and exact edits

Quoted old text is copied from `spec-final/`. Table rows are whole rows, so the writer can find each one by its `#`.

### P1. Row 41 (LLaDA count)

- **Evidence checked:** keyword count over the 84 PDFs (`pdftotext -layout`, then `grep -i -l` and `grep -l`): "llada" 73 files (case-insensitive), "LLaDA" 69 files. Same count: "Dream" 65, "Fast-dLLM" 55, "Nemotron" 11. `decisions/01` line 91 already reads "73 of 84" (erratum applied). `spec-final/` never states 64.
- **Exact edit:** old: `| 41 | LLaDA is mentioned in 64 of the 84 PDFs (most-cited dLLM in the folder) | `decisions/01` Q2.4; dLLM candidates note (agent grep, approximate) | no | spec.md Q2.4 (reason for the agent's call) | | |`
  new: `| 41 | LLaDA is mentioned in 73 of the 84 PDFs (69 with the exact string "LLaDA"); the most of the dLLM names counted (Dream 65, Fast-dLLM 55, Nemotron 11). Keyword counts, not citation counts | keyword count over `literature/pdfs/` (`pdftotext -layout`, `grep -i -l`), Task 5 check; `decisions/01` Q2.4 (erratum 2026-11-02) | yes (keyword count only) | spec.md Q2.4 (reason for the agent's call) | | |`
- **Cross-file effects:** none in `spec-final/`.

### P2. Row 38 (dInfer)

- **Evidence checked:** 2510.08666 abstract: "Through this combination of algorithmic innovations and system enhancements, dInfer achieves substantial efficiency gains..."; "Compared to prior systems, dInfer delivers a 10× speedup over Fast-dLLM". §4.1: batch 1, generation length 1024, block 64, 8×H800. §4.2: TPS 680.71 vs 63.61 over six benchmarks "when achieving similar model performance". introduction (line 79): "Beyond algorithmic improvements, dInfer integrates several system-level optimizations". Tables 4–6 ablate decoding algorithms, not systems alone. No system-only number found.
- **Exact edit:** old: `| 38 | dInfer reports 10× over Fast-dLLM from systems work alone | `decisions/01` Q2.7 (2510.08666 via subagent) | no | spec.md Q2.7 | | |`
  new: `| 38 | dInfer reports about 10× over Fast-dLLM for algorithmic and system changes together (LLaDA-MoE, 8×H800, batch 1, generation length 1024; TPS 680.71 vs 63.61 over six benchmarks). The paper does not separate the two | 2510.08666 abstract; §4.1 (configuration); §4.2 (Table 1 text) | yes | spec.md Q2.7 (via `decisions/01`, erratum 2026-11-02) | | |`
- **Cross-file effects:** spec.md:377 repeats "from systems work alone" (see X2).

### P3. Row 39 (Uno)

- **Evidence checked:** 2609.04010 introduction (text lines 84–99): "Their speedups also vanish at large inference batch sizes"; "Thus, practical acceleration should be evaluated at realistic batch sizes." Baselines EAGLE-3 and DFlash (lines 115–116; "Lossless Baselines" paragraph, lines 781–786). No "must beat" wording found.
- **Exact edit:** old: `| 39 | Uno argues a practical dLLM must beat a speculative AR | `decisions/01` Q2.7; issue #12 (2609.04010) | no | spec.md Q2.7 | | |`
  new: `| 39 | Uno says that "practical acceleration should be evaluated at realistic batch sizes", because batch-size-one speedups may overstate what survives concurrency. Its lossless baselines are EAGLE-3 and DFlash. It does not say a dLLM "must beat" a speculative AR | 2609.04010 introduction (paragraph ending "realistic batch sizes"); experiments, "Lossless Baselines" | yes | spec.md Q2.7 (via `decisions/01`, erratum 2026-11-02); issue #12 | | |`
- **Cross-file effects:** spec.md:378 repeats "has to beat" (see X3).

### P4. Row 13 (Fayyaz et al.)

- **Evidence checked:** 2610.25835 §2: the rewriting tasks include "German-to-English translation on WMT23" (lines 116–120). Figure D.1 caption: "DiffusionGemma translates the same 200 English FLORES sentences into 25 languages... The vertical line shows English for reference (28 tokens per sentence); it is the source language, so it has no cost." Table D.1 lists the 25 target languages, including Spanish (16.9 vs 5.3 forward passes per sentence for Armenian vs Spanish). The abstract phrase "double multilingual tax" appears at lines 73 and 438.
- **Exact edit:** old: `| 13 | Fayyaz et al. describe a "double multilingual tax" in diffusion decoding; Spanish is one of their 25 languages (DiffusionGemma); they have no English output | 2610.25835v1 abstract/§1, Fig. D.1, Table D.1; "no English output" via `drafts/review-e0-e2-v1.md` | partly (phrase and Spanish rows read; "no English output" not checked) | spec.md Q2.2, §15 | | |`
  new: `| 13 | Fayyaz et al. describe a "double multilingual tax" in diffusion decoding; Spanish is one of their 25 target languages (DiffusionGemma). In the 25-language run English is only the source (no cost, Fig. D.1, Table D.1). English is an output in their WMT23 German→English rewriting task | 2610.25835v1 abstract and §1; §2 (WMT23 de→en task); Fig. D.1 caption; Table D.1 | yes | spec.md Q2.2 (spec.md:318 must change, see X1), §15 | | |`
- **Cross-file effects:** spec.md:318 ("they had no English output") (X1).

### P5. Row 40 (Kim et al.)

- **Evidence checked:** 2510.04146 §3.5 (lines 290–323) and Fig. 4: for block-wise LLaDA (dual cache, from Fast-dLLM; models in §3 are LLaMA-3-8B-Instruct and LLaDA-8B-Instruct), throughput "plateaus around 8" at Lp = 128, while the ARM "scales effectively up to a batch size of 16". Experiments run on "a single NVIDIA A100 (80 GB)" (line 304). Appendix C, Fig. 5: with fewer sampling steps the curve "still plateaus around a batch size of 8". Lp = 2k is the other prompt length.
- **Exact edit:** old: `| 40 | Kim et al.: LLaDA throughput stops growing with batch | `decisions/01` Q2.4 (2510.04146 via subagent) | no | spec.md Q2.4 | | |`
  new: `| 40 | Kim et al.: block-wise LLaDA with dual cache (the Fast-dLLM variant) plateaus around batch 8 at prompt length 128, while the autoregressive model keeps scaling to batch 16. Their setting (block-wise, dual cache, A100 80 GB) is not ours (pure diffusion, no cache, cap 512) | 2510.04146 §3.5 and Fig. 4 (A100 80 GB); Appendix C, Fig. 5 | yes | spec.md Q2.4 (spec.md:348 must change, see X4) | | |`
- **Cross-file effects:** X4.

### P6. Row 45 (adjacency; SetCommit)

- **Evidence checked:** 2506.19037 Table 11 (rendered p. 15): LLaDA-8B-Base, 150 samples per row; columns DUS, SC, EB, CB. "% Isolated Tokens" for SC: MATH500 51.0 (B = 16), 49.8 (B = 32); HumanEval 49.0 (B = 16), 42.1 (B = 32). So SC leaves 49.0–57.9% of co-decoded tokens adjacent (100 minus isolated) and 42.1–51.0% isolated. DUS: 100% isolated. The table's caption and text measure spacing and isolation, not broken words. 2610.31120 Fig. 3 caption: "Center: paired GSM8K accuracy differences from clustered top-k (pp), averaged over four source-progress anchors"; the dispersed rule gains 4.27 pp; "95% paired bootstrap CIs over 240 prompts". Figure 3 is about accuracy, not word breaks.
- **Exact edit:** old: `| 45 | Known adjacency effect: confidence co-reveals 49-58% adjacent tokens and DUS separates them (2506.19037 Table 11); dispersed SetCommit beats grouped top-k by +4.27 pp (2610.31120 Fig. 3) | `decisions/01` Q3b.2; experiment-spec research note §5 (subagent) | no | spec.md Q3b.2 | | |`
  new: `| 45 | Adjacency effect: on LLaDA-8B-Base, self-confidence selection leaves 49–58% of co-decoded tokens adjacent (42–51% isolated) at B = 16 and 32 on MATH500 and HumanEval; DUS isolates 100%. A dispersed SetCommit rule gains +4.27 pp over clustered top-k on GSM8K (one shared state, 240 prompts, paired 95% CI). Neither source measures broken words | 2506.19037 Table 11 (spacing and isolation); 2610.31120 Fig. 3 (GSM8K accuracy, centre panel) | yes | spec.md Q3b.2 (spec.md:513 must change, see X6) | | |`
- **Cross-file effects:** X6; `shells.md` and `results-schema.md` mention DUS/SetCommit but not broken words (no change needed there unless they repeat the wording).

### P7. Row 46 (random vs confidence)

- **Evidence checked:**
  - 2510.04767 (ParallelBench): the section headed "5 REALISTIC BENCHMARK: PARALLELBENCH" (line 422) is the benchmark; "6 BENCHMARK RESULTS AND ANALYSIS" (line 457) holds the comparison. Text (lines 540–548): "For Replace Random and Shuffle (C(Y|X) > 0), Random Top-k conversely outperforms Confidence Top-k"; "for Reverse and Replace Index, Confidence Top-k outperforms Random Top-k"; "no universally superior unmasking method exists". These are ordering results on its tasks (Reverse, Replace Index, Replace Random, Shuffle, and others), not grouping rules.
  - 2608.25505 §6.1: LLaDA-8B-Base, Dream-v0-Base-7B and Qwen2.5-0.5B (converted to masked diffusion); §6.2: "Confidence selection has 2.1–2.7 bits/token higher NLL than batch-matched random selection"; §6.3: GSM8K, first 200 problems, five rounds of 16 positions; "Confidence is worse than both other rules (p < 0.001)". These are base models, not Instruct.
- **Exact edit:** old: `| 46 | Random grouping can beat confidence grouping (2608.25505 §6.2; ParallelBench 2510.04767 §5) | experiment-spec research note §9; `drafts/review-e3-v1.md` | no | spec.md §6.0 | | |`
  new: `| 46 | Random selection can beat confidence selection (an ordering choice, not a grouping rule): on ParallelBench, random top-k beats confidence top-k on Replace Random and Shuffle but not on Reverse or Replace Index. In 2608.25505, random beats confidence on held-out NLL (§6.2) and on GSM8K accuracy with base models (§6.3, five rounds of 16 positions) | 2510.04767 §6 (results; §5 is the benchmark definition); 2608.25505 §6.1–6.3 | yes | spec.md §6.0 and the tier-1 control (spec.md:492, see X7); review §3.5 ordering axis | | |`

### P8. Row 49 (Entropy-Valley and "no paper")

- **Evidence checked:** 2608.22274 (Entropy-Valley) is a length-selection paper for masked-diffusion MT on EnZh, ZhEn and EnDe, with LLaDA-8B-Base + LoRA. Its reveal-order diagnostic (Fig. 3C, "Length choice versus reveal order") fixes the target length to the reference and compares MED with strict left-to-right and random order on EnZh: "Strict left-to-right and random order also score below MED" (line 478). "Only" is a non-systematic search result, consistent with `literature/README.md` §6 ("the C searches were not exhaustive").
- **Exact edit:** old: `| 49 | No paper compares planners in Spanish; only Entropy-Valley (2608.22274) compares planners outside English (en-zh) | experiment-spec research note §4, §7 (non-systematic subagent search) | no (consistent with row 14) | spec.md §15 | | |`
  new: `| 49 | No paper in the folder compares planners in Spanish. Entropy-Valley (2608.22274) compares reveal orders on English→Chinese with the target length fixed; it is a length-selection paper on MT. The "only" comes from a non-systematic search | 2608.22274 Fig. 3(C) and the reveal-order paragraph (EnZh); `literature/README.md` §6 (search limits) | yes for 2608.22274; "only" is a search result, not checked | spec.md §15 (spec.md:798 must change, see X8) | | |`

### P9. Row 5 (Peng et al.; hedge and pair)

- **Evidence checked:** 2510.18480 §5.1.1 (lines 386–390): "We select LLaDA-8B-Instruct, LLaMA3.1-8B-Instruct, and Fast-dLLM v2-7B as the representative models for DLM, AR and block diffusion." §5.3.2 (line 813 onward; text on p. 13): "when the batch size is small (e.g., batch size of 2 for 5-shot and batch size of 4 for 0-shot), Block Diffusion LLM performs better than AR; beyond this point, the trend reverses." §4.2.1: one A800 80 GB, FP16, HF Transformers, SDPA.
- **Exact edit:** old: `| 5 | Block diffusion with "+parallel" beats AR only at small batch ("batch size of 2 for 5-shot and batch size of 4 for 0-shot"); beyond that the trend reverses | 2510.18480v3 §5.3, p. 13 | yes | spec.md Q2.4 | | |`
  new: `| 5 | Peng et al. (§5.3.2, p. 13): block diffusion with "+parallel" performs better than AR "when the batch size is small (e.g., batch size of 2 for 5-shot and batch size of 4 for 0-shot)"; "beyond this point, the trend reverses". Their block model is Fast-dLLM v2-7B and their AR model is LLaMA3.1-8B-Instruct (GSM8K, A800, FP16); this is not our Qwen2.5-7B pair | 2510.18480v3 §5.1.1 (models), §5.3.2 (batch size, p. 13), §4.2.1 (hardware) | yes | spec.md Q2.4, §2.4 (spec.md:348 and :351 must change, see X5) | | |`

### P10. Row 9 (Fig. 4 labels)

- **Evidence checked:** rendered Fig. 4 (2509.26328 p. 6). Labels 4.06, 3.66, 3.36, 3.00, 2.64, 1.00 sit beside the red accuracy curve at τ = 0.5, 0.6, 0.7, 0.8, 0.9, 1.0. Blue throughput labels: 152.8, 138.2, 127.2, 114.7, 101.7, 39.1. The caption gives no unit: "Accuracy and throughput under different thresholds on GSM8K. Threshold 0.9 is selected, offering a 2.6× speedup with minimal accuracy drop." The label 1.00 at τ = 1.0 (the non-parallel baseline) and 2.64 at τ = 0.9 are consistent with tokens per forward; 101.7 / 39.1 = 2.60 is the throughput ratio in the text. This is a hypothesis from the figure, not a stated unit.
- **Exact edit:** old: `| 9 | Fig. 4 point labels 4.06 / 3.66 / 3.36 / 3.00 / 2.64 / 1.00 for τ = 0.5-1.0; whether they are tokens per step is not stated in the legend | 2509.26328v1 Fig. 4, via `vault/10-research/investigations/2026-11-02-comparison-models.md` §6 | partly (I saw "4.06" in the extracted text, not the rest) | spec.md §12 (A3: TPF 2.5 assumption) | | |`
  new: `| 9 | Fig. 4 (GSM8K, τ = 0.5–1.0) has point labels 4.06 / 3.66 / 3.36 / 3.00 / 2.64 / 1.00 beside the accuracy curve; the caption gives no unit. [hypothesis: tokens per forward; the 1.00 at τ = 1.0 and the 2.64 at τ = 0.9 match that reading, and 2.64 is close to the 2.6× throughput ratio in the text] | 2509.26328 Fig. 4 (rendered p. 6; caption; §4.2 text) | yes (rendered figure) | spec.md §12 (A3: TPF 2.5 assumption) | | |`

### P11. C1 (Nemotron Table 5; R3 asked to verify)

- **Evidence checked:** rendered Table 5 (2607.05722 p. 11). Row "Nemotron-Labs-Diffusion-8B": Accuracy AR 63.61 (TPF 1.00), Diff. 63.18 (TPF 2.57), Linear SS 62.81 (5.99), Quad SS 64.04 (6.38). Qwen3-8B average 62.75 (AR baseline). The text checks the column reading: "+0.43%" = 63.18 − 62.75; AR mode "+0.86%" = 63.61 − 62.75. R3's reading is correct.
- **Exact edit:** old C1 text: `The "Average over All Tasks" row reads 63.61, 63.18, 62.81, 64.04 over TPF 1.00, 2.57, 5.99, 6.38 ... Which column is which is not clear from the extracted layout`. new: replace the last sentence with "Columns confirmed on the rendered page: AR 63.61 (TPF 1.00), Diff. 63.18 (TPF 2.57); the text's +0.43 = 63.18 − Qwen3-8B 62.75 confirms." Location: "2607.05722v1 Table 5 (rendered p. 11) and the text next to Fig. 8" becomes "2607.05722v1 Table 5 (rendered p. 11)".
- **Cross-file effects:** none; `decisions/03` §2 reading is correct.

### P12. Row 12 (Jazbec et al.)

- **Evidence checked:** 2512.09106 author list begins "Metod Jazbec, Theo X. Olausson, Louis Béthune..." (R3's "Jazbec's Table 4"). Table 4 (BL = 256, GSM8K), rendered p. 39: Random at NFE 256 = 51.6 ± 1.2; Fast-dLLM peaks at 38.7 at NFE 32.1. The garbled text layout had mislabelled the columns, but the rendered table confirms the row.
- **Exact edit:** old: `| 12 | Fast-dLLM threshold at block length 256 on GSM8K peaks at 38.7% (NFE 32.1); random unmasking reaches 51.6 ± 1.2% at NFE 256 | 2512.09106v4 Table 4 (BL = 256, GSM8K) | yes (layout garbled; column assignment inferred) | spec.md §17 | | |`
  new: `| 12 | Jazbec et al. (2512.09106) Table 4, BL = 256, GSM8K: the Fast-dLLM threshold peaks at 38.7% (NFE 32.1); random unmasking reaches 51.6 ± 1.2% at NFE 256 | 2512.09106v4 Table 4 (rendered p. 39; text layout garbled) | yes (checked on the rendered table) | spec.md §17 | | |`

### P13. Row 8 (Fast-dLLM v2 at τ = 0.9)

- **Evidence checked:** 2509.26328 §4.2 text (p. 6): "with a threshold of 0.9, we observe only a marginal drop in GSM8K accuracy, while throughput increases significantly from 39.1 to 101.7 tokens/s—yielding a 2.6× speedup." The caption and text do not say which model size Fig. 4 uses (§4.1 covers both 1.5B and 7B). Figure 5 (A100/H100) is explicitly 7B.
- **Exact edit:** old: `| 8 | Fast-dLLM v2 at threshold 0.9: throughput 39.1 → 101.7 tokens/s (2.6×) on GSM8K with a marginal accuracy drop | 2509.26328v1 §4.2, Fig. 4 text | yes | not used as a number; context for spec.md §2.1 (τ = 0.9 is the authors' speed setting) | | |`
  new: `| 8 | Fast-dLLM v2 at threshold 0.9 (model size not stated for Fig. 4): throughput 39.1 → 101.7 tokens/s (2.6×) on GSM8K with a marginal accuracy drop | 2509.26328 §4.2 text next to Fig. 4 (caption: "Threshold 0.9 is selected, offering a 2.6× speedup") | yes | not used as a number; context for spec.md §2.1 (τ = 0.9 is the authors' speed setting) | | |`

### P14. Row 11 (EOS suppression) and C2, C3

- **Evidence checked:**
  - App. B.4 (text near lines 1661–1666): "for HumanEval, MBPP, GSM8K, Math, and GPQA, we set the confidence score of the |EOS| token to zero during pure diffusion sampling."
  - App. B.6 (line 1797): the same five tasks; "For LLaDA Instruct, the number of sampling steps is set equal to the answer length" (3 for MMLU and HellaSwag, 64 for GPQA, 256 for MBPP and MMLU-Pro, 512 for HumanEval, GSM8K, Math and ARC-C).
  - So HumanEval is in the EOS-zero list (C3 is right), and `logits_eos_inf` for HumanEval comes only from EVAL.md (not in the folder).
  - Table 8 (rendered p. 24; LLaDA-8B-Instruct, block length 32 for efficiency): GSM8K 77.5 (block-32 LLaDA) vs 69.4 (pure); Math 42.2 vs 31.9; HumanEval 46.3 vs 49.4; MBPP 34.2 vs 41.0; GPQA 31.3 vs 33.3; MMLU-Pro 34.8 vs 37.0; ARC-C 85.4 vs 88.5. Caption: "Pure diffusion sampling achieves the best overall performance."
- **Exact edit (row 11):** old: `| 11 | EOS suppression per task per EVAL.md: on for GSM8K, Math, GPQA, MBPP; `logits_eos_inf` for HumanEval; off for MMLU, MMLU-Pro, HellaSwag, ARC-C; pure diffusion (block = generation length, steps = length) is the authors' scoring setting | LLaDA repo `EVAL.md` and 2502.09992 App. B.6, via `decisions/03` §4 (subagent) | no (App. B.4 list read, row 10; EVAL.md not read) | spec.md §2.1, deviation-log.md | | |`
  new: `| 11 | EOS-confidence suppression per task: zero for HumanEval, MBPP, GSM8K, Math and GPQA (App. B.4 and B.6); the `logits_eos_inf` form for HumanEval is from EVAL.md (not in the folder); not in the list for MMLU, MMLU-Pro, HellaSwag, ARC-C. Pure diffusion (block = generation length, steps = answer length) is the authors' setting for conditional-generation benchmarks (App. B.6) | 2502.09992 App. B.4 (list and reason), App. B.6 (pure diffusion; steps = answer length); LLaDA repo `EVAL.md` (via `decisions/03` §4; not read) | partly (B.4 and B.6 read in the PDF; EVAL.md not) | spec.md §2.1, deviation-log.md | | |`
- **Exact edit (C2, Section 2):** append to C2's "Why it matters" cell: "Instruct Table 8: block 32 beats pure diffusion on GSM8K (77.5 vs 69.4) and Math (42.2 vs 31.9); pure diffusion is higher on HumanEval, MBPP, GPQA, MMLU-Pro and ARC-C. Caption claim is the authors' summary."
- **Cross-file effects:** the Part 1 LLaDA row (P25) uses the same Table 8 facts.

### P15. Rows 1–7, 10, 14–16 (read-in-source and location refinements)

- **Evidence checked (all re-read this session):**
  - Row 1: §IV-C text: "Only 2.511 s (24.4%) of that is GPU kernel time" of 10.28 s; LLaDA-8B-Instruct with D2F LoRA on one H200, 512-token budget.
  - Row 2: §IV-C and the profiler-methodology appendix: `key_averages()` "returning exactly twice the true value in our profiler build".
  - Row 3: abstract ("benchmarks with short generation budgets (< 320 tokens) understate serving variance") and §III-D (317.4 and 323.5 average tokens).
  - Row 4: §4.2.1–4.2.2 (A800 80 GB, FP16, HF Transformers, SDPA; "even after an '<eos>' token is produced").
  - Row 6: §4.2 text on Fig. 5: A100 up to 1.5× at batch 64; H100 up to 1.8×; Fast-dLLM v2 (7B) vs Qwen2.5-7B-Instruct.
  - Row 7: App. A.4 heading "Evaluation Protocol" and list (block size 32, sub-block 8, "Parallel decoding disabled (threshold = 1)"). The location can now be "App. A.4 (heading read)".
  - Row 10: App. B.4 pure-diffusion EOS paragraph, as above.
  - Row 14: 2 files contain "spanish": 2610.25835 (4 hits) and 2603.12996 (DAPD; 4 hits, English example about the Spanish Civil War).
  - Row 15: all 84 page-1 stamps match the filename id and the version in `spec-final/spec.md` Appendix A (checked by script).
  - Row 16: `src/dllm_planners/bench/plan.py:41–52`: comment labelled "[hypothesis: rough linear extrapolations ...]", "about 37 s on the L4" (Dream only measured); the dict values are 37, 25, 45.
- **Exact edit:** row 7 "Read in source" yes → "yes (App. A.4 heading and list)". Other rows: the verdict table (§3).

### P16 and P17. Rows 16–37 and 42–61 (verdicts)

- **Evidence checked:** see §3 (one line per row). Rows that are external (issues, model cards, HF, lm-eval, datasets not in the repo) are marked "no" and not checked. The reasons are stated per row.
- **Exact edit:** the "Read in source" cell and the new agent-check columns change per §3. No other text changes except rows 43, 47, 50–54, 57 (caveats in §3) and rows 48 and 33 (P18 and P19).

### P18. Row 48 (post-training; Nemo-FT)

- **Evidence checked:**
  - 2509.26328 §4.1: "For training, we use the LLaMA-Nemotron post-training dataset", and Qwen2.5-1.5B and 7B "tuned with next token prediction under the same dataset and training steps, are incorporated". Table 1 reports the control: Qwen2.5-7B-Nemo-FT average 59.6; Qwen2.5-1.5B-Nemo-FT average 44.3.
  - The abstract footer says "Code and model will be publicly released" (no checkpoint link). So the control's results are published; the control's checkpoint is not.
  - 2508.15487 §4.1: Dream uses "AR-based LLM initialization" (which AR model is not checked here; `decisions/03` says Qwen2.5-7B).
  - 2502.09992 Table 5 (layout garbled): the "Total parameters" row reads 126,464 for the LLaDA 8B column, and LLaMA3 8B's 128,000 in the same row shows the row is the vocabulary size. LLaDA's text: "the vocabulary size differs due to a tokenizer adapted on our data".
- **Exact edit:** old: `| 48 | Fast-dLLM v2 adds extra SFT data over Qwen2.5-Instruct; the authors' Nemo-FT control is not published; Dream is Qwen2.5-7B + diffusion training + SFT; LLaDA is trained from scratch with its own tokenizer (vocab 126464) | experiment-spec research note §2 (2509.26328, 2508.15487, 2502.09992 via subagent); vocab: `vault/50-maps/open-questions.md` [medido: config.json] | no | spec.md §17 | | |`
  new: `| 48 | Fast-dLLM v2 trains on a subset of the LLaMA-Nemotron post-training data over Qwen2.5-Instruct. Its Table 1 reports the same-data NTP control (Qwen2.5-7B-Nemo-FT, 59.6 average); the paper says code and models "will be publicly released". Dream uses AR-based initialization (which AR model: not checked here). LLaDA is trained from scratch with its own tokenizer (vocabulary 126,464, Table 5) | 2509.26328 §4.1 and Table 1; 2508.15487 §4.1; 2502.09992 Table 5 (rendered as text; layout garbled) | yes | spec.md §17 (spec.md:820 must change, see X9) | | |`

### P19. Row 33 (tokens per word; conflict)

- **Evidence checked:**
  - `vault/90-attachments/main_idea.pdf`, Tabla 1 (FLORES-200 devtest, alphabetic words, tokens mapped to words by character offsets): LLaDA-8B English 1.073, Spanish 1.771; Dream-7B English 1.080, Spanish 1.461. The same figures are in `vault/10-research/concepts/fertility.md`, marked "verified visually".
  - `decisions/04` §2 (planning): LLaDA 1.26 English / 1.92 Spanish; Qwen 1.26 / 1.61; Nemotron 1.27 / 1.41.
  - Both sources use LLaDA's tokenizer on FLORES references, and both disagree for both languages. The likely cause is a different word definition (for example, counting punctuation or digits as words), but this is not checked.
- **Exact edit:** old: `| 33 | Tokens per word on FLORES references: Qwen 1.26 en / 1.61 es; LLaDA 1.26 / 1.92; Nemotron 1.27 / 1.41 | `decisions/04` §2 [planning] | no | spec.md Q0.1 | | |`
  new: `| 33 | Tokens per word on FLORES references: Qwen 1.26 en / 1.61 es; LLaDA 1.26 en / 1.92 es; Nemotron 1.27 en / 1.41 es [planning]. Conflict: the project's earlier measurement with the same tokenizer gives LLaDA 1.073 en / 1.771 es for alphabetic words (row 62) | `decisions/04` §2 [planning]; `vault/90-attachments/main_idea.pdf` Tabla 1 (read) | partly (the conflicting value read; 1.92 not reproduced) | spec.md Q0.1 (see P19, needs Ciro) | | |`

### P20. Section 2 (C1–C5)

- C1: P11.
- C2: P14 (Table 8 facts).
- C3: rendered text confirmed: App. B.4 and B.6 list HumanEval; the "logits_eos_inf" detail is from EVAL.md only.
- C4: Kim et al. Table 3 text: "73.6" (128 steps), "70.6" (64), "29.7" (16). Confirmed as text values; the GSM8K 4-shot label not checked.
- C5: 2608.23807 §IV-C: "a single request on the H200 at our standard 512-token generation" with the D2F LoRA. Confirmed as a single-request, single-setup result.

### P21. Table format

- **Proposal:** add two columns after "Read in source by spec-writer?": `R3 reviewer check (agent, not human)` and `Task 5 check (agent, not human)`. Both are agent checks. Keep `Checked by (human)` and `Result` empty.
- **Exact edit (header):** old: `| # | Value or claim | Source and location | Read in source by spec-writer? | Used in | Checked by (human) | Result |`
  new: `| # | Value or claim | Source and location | Read in source by spec-writer? | R3 reviewer check (agent, not human) | Task 5 check (agent, not human) | Used in | Checked by (human) | Result |`
- **Intro note to add under "Every number…":** "The two agent-check columns are not human checks. R3 checked the rows named in `reviews/2026-11-02-spec-claude-review.md` §1 and §3.5; Task 5 checked the rest where a source was available. Rows marked 'no' were not checked against a source."

### P22. New rows 62–73

See §4.

### P23. Deviation log, Part 1, Claude run configuration

- **Evidence checked:**
  - `specs/comparison_experiment/README.md`, "Dry run": still loaded: the global `~/.claude/CLAUDE.md`, the `MEMORY.md` index of this repo's Claude project, an organization-instructions block and a `userEmail` block.
  - README, "Runs": attempt 1 (session `13e3bcad`) stopped after 44 turns and 6 minutes on the plan's usage limit (HTTP 429, "5-hour limit"); under the failure rule it counts as our side and was repeated without changing the prompt or the flags. Attempt 2 (session `41010b09`) completed, under a different Claude account after `/login`.
  - `run-env.txt`: `allowed_tools` matches the row.
  - The "What this run could see" note in the deviation log already lists these files; the Change column does not.
- **Exact edit:** old (full row): `| 2026-11-02 | Claude run configuration for this spec | The spec-writer runs with project settings only (`--setting-sources project`), no MCP servers (`--strict-mcp-config`), edits auto-accepted (`--permission-mode acceptEdits`) and an explicit `--allowedTools` list of read-only shell commands (`Bash(pdftotext *)`, `cat`, `ls`, `grep`, `head`, `tail`, `wc`, `sed -n`, `python -c`, `python3 -c`, per `specs/comparison_experiment/run-env.txt`). This replaces an earlier decision to use the runner's normal Claude Code setup. **What this run could see** (recorded by the spec-writer): see the note below the table | Keep the runner's personal context out of the committed trace; let anyone rerun with the same context; stay closer to the Codex run; remove plugin hooks that push the model to ask the human (`specs/comparison_experiment/README.md`) | Ciro (2026-11-02, spec session, on the agent's recommendation) |`
  new (full row): `| 2026-11-02 | Claude run configuration for this spec | The spec-writer runs with project settings requested (`--setting-sources project`), no MCP servers (`--strict-mcp-config`), edits auto-accepted (`--permission-mode acceptEdits`) and an explicit `--allowedTools` list of read-only shell commands (`Bash(pdftotext *)`, `cat`, `ls`, `grep`, `head`, `tail`, `wc`, `sed -n`, `python -c`, `python3 -c`, per `specs/comparison_experiment/run-env.txt`). This replaces an earlier decision to use the runner's normal Claude Code setup. **Isolation was incomplete:** the runner's global `~/.claude/CLAUDE.md`, the auto-memory index `MEMORY.md` of this repo's Claude project, an organization-instructions block and a `userEmail` block still loaded, in the 2026-11-02 dry run and in the run (`specs/comparison_experiment/README.md`, "Dry run" and "Runs"). **Two attempts:** attempt 1 (session `13e3bcad`) stopped after 44 turns on the plan's usage limit; it counts as our side under the failure rule and wrote no files. Attempt 2 (session `41010b09`, under a different Claude account after `/login`) completed. Same frozen commit, model and flags in both. **What this run could see** (recorded by the spec-writer): see the note below the table | Keep the runner's personal context out of the committed trace (partly met: the global CLAUDE.md, memory and email still loaded, see Change); let anyone rerun with the same context (partly met: a rerun on another machine sees a different version of the runner's files; record the difference); stay closer to the Codex run; remove plugin hooks that push the model to ask the human (`specs/comparison_experiment/README.md`) | Ciro (2026-11-02, spec session, on the agent's recommendation). The corrected isolation note needs Ciro's confirmation |`
- **Cross-file effects:** `specs/comparison_experiment/README.md` "Fairness and harness notes" says the same thing ("project settings only"). The README is outside `spec-final/`; flag it to the README owner.

### P24. Deviation log, Part 1, Dream decoding

- **Evidence checked:** `decisions/03` §2 table (Dream row): "sampled: T 0.1, top-p 0.9, top-k 50; 2 seeds". `decisions/03` §4 (Dream subsection, line 135): "Sampled recipe: entropy order, T 0.1, top-p 0.9, 2 seeds" (no top-k). `open-decisions.md` OD-14: top-k 50 is [proposed]; it is the harness default (`DREAM_TOP_K`, `src/dllm_planners/runs/profiles.py:117`, from `dream.py:60`), the official sampler's implicit default when `top_k` is not passed (comment at `dream.py:57–58`); the authors' source for it is not found (`vault/10-research/investigations/2026-11-02-comparison-models.md` §1).
- **Exact edit:** old (full row): `| 2026-11-02 | Dream decoding | Dream-v0-Instruct-7B is sampled (entropy order, T 0.1, top-p 0.9; 2 seeds; same per-item seed in every cell) while every other model is greedy | Greedy (T 0) collapses the Instruct model: GSM8K 81.80 → 34.95 per DreamLM/Dream issue #56 (reported by agent, unverified); the authors' eval recipe samples at T 0.1 | Ciro (`decisions/03` §2 and §4) |`
  new (full row): `| 2026-11-02 | Dream decoding | Dream-v0-Instruct-7B is sampled (entropy order, T 0.1, top-p 0.9; 2 seeds; same per-item seed in every cell) while every other model is greedy. The harness also applies top-k 50, the official sampler's implicit default when `top_k` is not passed; the value has no author source and is OD-14 [proposed], not decided | Greedy (T 0) collapses the Instruct model: GSM8K 81.80 → 34.95 per DreamLM/Dream issue #56 (reported by agent, unverified); the authors' eval recipe samples at T 0.1 | Ciro (sampling: `decisions/03` §2 and §4). Top-k 50 is not approved by this row (OD-14) |`
- **Needs Ciro:** confirm that top-k 50 stays a listed divergence with status "proposed" until OD-14 is decided.

### P25. Deviation log, Part 1, LLaDA canvas and EOS

- **Evidence checked:** App. B.4 and B.6 (pure diffusion for conditional generation; EOS-zero list; steps equal the answer length); Table 8 (block 32 beats pure on GSM8K and Math for the Instruct model; pure is best on five other metrics). `decisions/03` §4 line 126: "EOS suppression: per task, as EVAL.md: on for math; off for multiple choice (MMLU-ProX). No source exists for IFEval or translation, so the pilot decides there." The row's per-task list matches that.
- **Exact edit:** old (full row): `| 2026-11-02 | LLaDA canvas and EOS handling | LLaDA runs pure diffusion (block = generation length) with EOS-confidence suppression set per task (on for MGSM, off for MMLU-ProX, decided by the pilot for FLORES). This differs from the current pilot config `configs/experiments/h001-pilot.yaml`, which runs LLaDA with `block_size: 32` and the adapter's default suppression on (`models/llada.py:51`, `eos_suppress: bool = True`) [sourced: both files, read in this run] | Pure diffusion with per-task suppression is the authors' scoring setting (LLaDA App. B.4, EVAL.md, reported by agent; App. B.4's suppression list read by me in the PDF); block 32 with suppression on is a combination no source documents | Ciro (`decisions/03` header and §4) |`
  new (full row): `| 2026-11-02 | LLaDA canvas and EOS handling | LLaDA runs pure diffusion (block = generation length) with EOS-confidence suppression set per task (on for math, including MGSM; off for MMLU-ProX; decided by the pilot for FLORES, since no source covers translation). This differs from the current pilot config `configs/experiments/h001-pilot.yaml`, which runs LLaDA with `block_size: 32` and the adapter's default suppression on (`models/llada.py:51`, `eos_suppress: bool = True`) [sourced: both files, read in this run] | Pure diffusion with per-task suppression is the authors' setting for their conditional-generation benchmarks (App. B.4 and B.6, read in the PDF; EVAL.md reported by agent). It is their choice, not a measured advantage on our tasks: in their Table 8 (LLaDA-8B-Instruct) block 32 scores higher on GSM8K (77.5 vs 69.4) and Math (42.2 vs 31.9), and pure diffusion scores higher on HumanEval, MBPP, GPQA, MMLU-Pro and ARC-C. Block 32 with suppression on is a combination no source documents | Ciro (`decisions/03` header and §4). The Table 8 note needs Ciro's confirmation; the decision is unchanged |`
- **Needs Ciro:** awareness and confirmation of the reason text. The decided item is not changed.

### P26. Deviation log, Part 1, operating points

- **Evidence checked:** 2502.09992 App. B.6 (LLaDA Instruct steps = answer length, i.e. one token per step, read in the PDF). Dream's recipe `diffusion_steps = max_new_tokens` is reported by agent from WebFetch and is not checked here.
- **Exact edit:** old (full row): `| 2026-11-02 | Operating points vs the authors' quality settings | Fast-dLLM v2 at τ = 0.9 (its paper's Table 1 quality scores use "Parallel decoding disabled (threshold = 1)", App. A.4 [sourced: 2509.26328, read in the PDF]); LLaDA and Dream at 2 and 4 tokens per step in E2 (their authors' quality recipes use one token per step, reported by agent); one token per step appears only as E3a's k = 1 point | E2 compares dLLMs at the settings people actually use; one-token-per-step settings prove nothing in the dLLM vs AR comparison | Ciro (`decisions/01` §1, `decisions/03` §2) |`
  new (full row): `| 2026-11-02 | Operating points vs the authors' quality settings | Fast-dLLM v2 at τ = 0.9 (its paper's Table 1 quality scores use "Parallel decoding disabled (threshold = 1)", App. A.4 [sourced: 2509.26328, read in the PDF]); LLaDA and Dream at 2 and 4 tokens per step in E2 (LLaDA's authors set the steps equal to the answer length, i.e. one token per step [sourced: 2502.09992 App. B.6, read in the PDF]; Dream's recipe uses `diffusion_steps = max_new_tokens` [reported by agent, WebFetch, not checked]); one token per step appears only as E3a's k = 1 point | E2 compares dLLMs at the settings people actually use; one-token-per-step settings prove nothing in the dLLM vs AR comparison | Ciro (`decisions/01` §1, `decisions/03` §2) |`

### P27. Deviation log, Part 1, AR partner (Llama-3)

- **Evidence checked:** `decisions/03` §1 (line 30): "[sourced: model cards and paper, via subagent] It needs gated access and a ~16 GB download, so ask first." The card and the size were not checked here. The LLaDA paper's comparison with LLaMA3 8B is in §2 (architecture comparison, lines 228–229); Peng et al. use Llama-3.1-8B-Instruct (footnote 4) — both confirmed.
- **Exact edit:** in the Reason cell, change "Llama-3.1 needs gated access and a ~16 GB download." to "Llama-3.1 needs gated access and a ~16 GB download (reported by agent, `decisions/03` §1; not checked)."

### P28. Revision-log header (proposal only)

- **Placement:** after the file's opening paragraph and before "## Part 1. Protocol divergences decided before preregistration". The orchestrator writes the rows.
- **Text:**

  ```
  ## Revision log: spec-claude to spec-final (2026-11-02)

  Each change applied to `spec-final/` after the review (`reviews/2026-11-02-spec-claude-review.md`), with the review ID that asked for it. Written by the orchestrator from the Phase 1 proposals.

  | Date | Item | Change | Reason (review ID) | Approved by |
  |---|---|---|---|---|
  | | | | | |
  ```

### P29. Part 1 rows that read correctly (no change)

- Row 9 (MMLU-ProX 0-shot CoT): `decisions/04` §3 B and §8 confirm it; the planning figures are labelled.
- Row 10 (FLORES chrF++ on FLORES+): `decisions/02` table (`CHRF(word_order=2)`, per-sentence statistics) and `decisions/04` §8 (1012 sentences, both directions, cap 128, first newline). The split sizes are not checked (see §7).
- Row 11 (IFEval not run on LLaDA or Dream): `decisions/04` §3 A, decision (c), with the "about 200 prompts" middle ground. Consistent.
- Row 15 (Q2.9 at 2 tokens per step): `decisions/01` Q2.9 (line 102), `decisions/04` §7 (line 123), `decisions/03` §2. Consistent.
- Row 17 (chat template and MGSM cap 512): `decisions/04` §8 (line 165). Consistent.
- Row 18 (small models removed): `decisions/03` header and §1 (table, line 15–25). Consistent; the pilot config still lists the small models (`configs/experiments/h001-pilot.yaml`), which the row already says.

---

## 3. Per-row verdicts (rows 1–61 and C1–C5)

"Read in source" is the new value for the "Read in source by spec-writer?" column. "R3" is the reviewer agent's check as summarised in the review (not human). "Task 5" is this agent's check. Action points to the change above.

| # | Read in source (new) | R3 (agent) | Task 5 (agent) | Action |
|---|---|---|---|---|
| 1 | yes (PDF text, §IV-C) | confirmed (24.4%) | confirmed | none |
| 2 | yes (PDF text, §IV-C and profiler appendix) | not in review | confirmed | none |
| 3 | yes (abstract; §III-D text, 317.4 / 323.5) | not in review | confirmed | none |
| 4 | yes (§4.2.1–4.2.2) | confirmed (forced length) | confirmed | none |
| 5 | yes (§5.1.1, §5.3.2 p. 13, §4.2.1) | R3: hedge | modify: "e.g.", pair differs | P9 |
| 6 | yes (§4.2 text on Fig. 5) | confirmed (1.5× at batch 64) | confirmed | none |
| 7 | yes (App. A.4 heading and list) | confirmed | confirmed | P15 |
| 8 | yes (§4.2 text; Fig. 4 caption) | not in review | numbers confirmed; model size not stated | P13 |
| 9 | yes (rendered Fig. 4, p. 6) | R3: units | modify: placement and hypothesis | P10 |
| 10 | yes (App. B.4 text) | not in review | confirmed | none |
| 11 | partly (App. B.4, B.6 read; EVAL.md not) | not in review | modify: HumanEval in EOS-zero list | P14 |
| 12 | yes (rendered Table 4, p. 39) | confirmed (Jazbec Table 4) | confirmed; name added | P12 |
| 13 | yes (abstract, §1, §2, Fig. D.1, Table D.1) | R3: English output wrong | modify: WMT23 de→en is English output | P4 |
| 14 | yes (84 PDFs, keyword count) | not in review | confirmed: 2 files | P15 |
| 15 | yes (all 84 stamps, script) | not in review | confirmed (ids and versions) | P15 |
| 16 | yes (repo comment, `bench/plan.py:41–52`) | not in review | confirmed; hypothesis label correct; the 37 s run is not linked | P15 |
| 17 | no (external issue #56; vault note) | not in review | not checkable here | none |
| 18 | no (external `eval_instruct/eval.sh`; WebFetch note) | not in review | not checkable here | none |
| 19 | yes (repo: `models/dream.py:53–60`, `runs/profiles.py:112–117`); official code not in repo | not in review | confirmed for the harness; official code not checked | none |
| 20 | partly (`runs/profiles.py:125–132` read; Dream README not in repo) | not in review | partly; check is at `profiles.py:125–132` (spec says 126–133) | none (line range) |
| 21 | partly (`profiles.py:315, 329`: `early_exit=False`; official generate not in repo) | not in review | harness part confirmed | none |
| 22 | partly (PDF: block 32, causal across blocks, KV reuse; "position 0 forced by AR head" not found in PDF text) | not in review | partly | none; the remote-code claim stays "reported by agent" |
| 23 | partly (`pyproject.toml:9` pins `transformers==4.57.6`; load test not re-run) | not in review | partly | none |
| 24 | no (SHA only in vault note §3; not in `configs/`) | not in review | not checkable; not pinned in configs (OD-4) | none |
| 25 | partly (Peng footnote 4, §5.1.1: Llama-3.1-8B-Instruct; Llama card external) | not in review | partly | P27 (AR partner row) |
| 26 | no (GSM1k paper not in folder) | not in review | not checkable | none |
| 27 | no (MGSM data not in repo) | not in review | not checkable | none |
| 28 | no (datasets not in repo; HF not accessed) | not in review | not checkable | none |
| 29 | no (datasets not in repo) | not in review | not checkable | none |
| 30 | no (planning arithmetic, `decisions/04` §2–3) | not in review | not checkable | none |
| 31 | no (planning estimate, `decisions/04` §3 A) | not in review | not checkable; hypothesis label correct | none |
| 32 | no (planning, `decisions/04` §2, §7) | not in review | not checkable | none |
| 33 | partly (vault PDF Tabla 1 read; conflict) | not in review | conflict with `decisions/04` | P19 (needs Ciro) |
| 34 | no (planning arithmetic) | not in review | not checkable | none |
| 35 | no (lm-eval 0.4.13 not installed; no YAML in repo) | not in review | not checkable | row 64–65 (new) |
| 36 | no (external datasheet; no NVIDIA page read here) | not in review | not checkable | none |
| 37 | no (derivation in metrics note; no formula in `src/`) | not in review | not checkable; hypothesis label correct | none |
| 38 | yes (2510.08666 abstract, §4.1–4.2) | R3: wrong | modify: combined changes | P2 |
| 39 | yes (2609.04010 introduction; baselines) | R3: wrong | modify: quotes, no "must beat" | P3 |
| 40 | yes (2510.04146 §3.5, Fig. 4, App. C Fig. 5; A100 80 GB) | R3: scope | modify: plateau near 8; setting | P5 |
| 41 | yes (keyword count, 84 PDFs) | R3: wrong | modify: 73 / 69 | P1 |
| 42 | no (2406.20052 not in folder) | not in review | not checkable | none |
| 43 | yes (2610.16516 §4.6, "Cross-word contamination") | not in review | confirmed; add OOV-proxy caveat | P17 |
| 44 | no (McHugh 2012 not in folder) | not in review | not checkable | none |
| 45 | yes (2506.19037 Table 11 rendered; 2610.31120 Fig. 3 text) | R3: wrong | modify: spacing, not broken words | P6 |
| 46 | yes (2510.04767 §6; 2608.25505 §6.1–6.3) | R3: wrong location | modify: §6; ordering; base models | P7 |
| 47 | yes (2610.31576 Table 27 caption) | not in review | confirmed; target is % of reference accuracy | P17 |
| 48 | yes (2509.26328 §4.1, Table 1; 2508.15487 §4.1; 2502.09992 Table 5) | not in review | modify: Nemo-FT results published | P18 |
| 49 | yes (2608.22274 Fig. 3C; reveal-order paragraph) | R3: wrong | modify: reveal orders on EnZh; "only" unverified | P8 |
| 50 | partly (keyword: 11 PDFs mention "prompt length"; not read per paper) | not in review | keyword level only | P17 (caveat) |
| 51 | yes (keyword: no NVIDIA L4 in the 84 PDFs; "L4" is layer names in 2608.22646, "L40S" in 2603.12996) | not in review | confirmed (keyword) | none |
| 52 | partly (`literature/README.md` §6 read) | not in review | confirmed as the search result; the README says the search was not exhaustive | P17 (wording: "not found in our search") |
| 53 | partly (keyword searches) | not in review | keyword level only | P17 (caveat) |
| 54 | partly (LLaDA and Dream MMLU-Pro reports read; other planner papers not read) | not in review | partly | P17 (caveat) |
| 55 | no (MGSM and MMLU-ProX papers not in folder; vault note read) | not in review | not checkable | none |
| 56 | no (HF API not accessed) | not in review | not checkable | none |
| 57 | yes (`results/h001-smoke/annotation_human_check.csv`: 50 rows, label column empty) | not in review | confirmed; no English sheet in `results/h001-smoke/` | none |
| 58 | partly (10 repo references read) | R3: partly | mostly confirmed; `manifest.py:87` is `src/dllm_planners/trace/manifest.py` | X15 |
| 59 | no (hypothesis; arithmetic) | not in review | label correct | none |
| 60 | partly (`decisions/01` §6; GCP note: 200 USD credits, L4 0.707 USD/h, 200 / 0.707 ≈ 283 h) | not in review | consistent with the hypothesis; the 260–280 derivation is not shown | none |
| 61 | yes (arithmetic: 1 / 1.875 = 0.533) | not in review | confirmed | none |
| C1 | yes (rendered Table 5, p. 11) | R3: verify | confirmed | P11 |
| C2 | yes (rendered Table 8, p. 24) | not in review | values and caption confirmed; block 32 beats pure on GSM8K and Math | P14 |
| C3 | yes (App. B.4 and B.6 text) | not in review | confirmed | none |
| C4 | yes (Kim Table 3 text) | not in review | confirmed (values) | none |
| C5 | yes (2608.23807 §IV-C) | not in review | confirmed | none |

**Note on review §4:** the review says rows 42–61 were checked by no reviewer, but review §1 and §3.5 record R3 findings on rows 45, 46 and 49. This proposal treats those three as R3-checked.

---

## 4. New rows 62–73 (for `paper-numbers-check.md` §1, after row 61)

Column order follows the new header (P21). Each row's "Read in source" value is the one to enter.

| # | Value or claim | Source and location | Read in source by spec-writer? | R3 (agent) | Task 5 (agent) | Used in | Checked by (human) | Result |
|---|---|---|---|---|---|---|---|---|
| 62 | With the LLaDA-8B tokenizer, 49.1% of Spanish alphabetic words split into two or more pieces vs 5.4% of English words; among generated tokens, 71.2% vs 11.9%. Dream: 33.4% (es) vs 5.9% (en). FLORES-200 devtest. A project measurement from an earlier document, not measured by this spec | `vault/90-attachments/main_idea.pdf` Tabla 1 and §1–§2 (p. 1–2); also in `vault/10-research/papers/ref-extension-fastdllm.md` §1 and `vault/10-research/concepts/fertility.md` | yes (vault PDF; layout garbled; values match the fertility note) | not in review | confirmed as the project's reported figure; not re-measured | spec.md:258 (cite the PDF, not `open-questions.md`; X10) | | |
| 63 | FLORES+ split sizes: devtest 1012 (used), dev 997 | `vault/10-research/investigations/2026-10-31-bilingual-benchmarks.md` row 4; `decisions/04` §2 and §8 (1012) | no (HF dataset page not accessed; `open-decisions.md` says sizes are unknown until access) | not in review | not checked against HF | spec.md §2.2; OD-11 (uses dev 997); X13 | | |
| 64 | lm-eval 0.4.13 FLORES default: 0-shot, prompt "English sentence: {src}\nSpanish sentence:", stop at newline, `facebook/flores`, metric chrF (no word n-grams) | `decisions/04` §2 table (line 26); `decisions/02` §1.2 | no (lm-eval not installed; its YAML not in repo) | not in review | not checkable here; check before any run | spec.md §2.2; deviation-log row 10 | | |
| 65 | lm-eval task names: `mgsm_native_cot_es` (first CPU test, `decisions/02` line 98); `mgsm_en_cot_es` (vault bilingual note, line 41) | `decisions/02` §1.2; `vault/10-research/investigations/2026-10-31-bilingual-benchmarks.md` | no (lm-eval not installed) | not in review | names not verified against lm-eval 0.4.13 | spec.md §2.2, §8 | | |
| 66 | "About 200 prompts": IFEval middle ground if rerun (about 200 fixed prompts without word-minimum items, cap 512, LLaDA's operating point only). Planning figure, not run | `decisions/04` §3 A (decision (c)) | no (IFEval dataset not in repo) | not in review | not checkable; consistent with deviation-log row 11 | deviation-log row 11 | | |
| 67 | "50 prompts written by Claude Code": `datasets/es-handwritten-v1.jsonl` has 50 rows, all `author: claude-code-draft`; its `source` field says `hand-written`; `datasets/README.md` marks the set DRAFT, pending review | `datasets/es-handwritten-v1.jsonl`; `datasets/README.md` | yes (file read: 50 rows, author counts) | not in review | confirmed; the `source` field and the README disagree on provenance (X16) | spec.md §8, §15 | | |
| 68 | Weight sizes: Dream-7B about 15.23 GB; LLaDA-8B about 16.03 GB; Nemotron-8B 16.98 GB bf16 plus 0.14 GB LoRA (3B 7.66 GB); LLaDA2.x-mini about 32.5 GB; DiffusionGemma about 52 GB. The spec's "weights 15–17 GB" | `vault/10-research/investigations/2026-10-17-cloud-gpu-options.md` table; `vault/10-research/investigations/2026-11-02-comparison-models.md` §3; `decisions/03` §1 | no (sizes from notes; HF file sizes not re-read) | not in review | not checkable here | spec.md A4 (line 688), §8.2, §11.2 | | |
| 69 | Llama-3.1-8B-Instruct: gated access and "a ~16 GB download" | `decisions/03` §1 (line 30; "via subagent") | no (model card external) | not in review | not checkable; reported by agent | deviation-log row 12 (P27) | | |
| 70 | Dream raises an error when its sampler reveals the mask id: the harness refuses to reveal the mask token | `src/dllm_planners/decoding/types.py:108–113` (ValueError "refusing to reveal the mask id"); `vault/50-maps/open-questions.md` ("Dream puede muestrear `<|mask|>`?": not seen in 14 parity cases or 2 smokes; not counted) | yes (code); frequency not counted | not in review (review §3.5 asks to source it) | confirmed (code); the frequency is unknown | spec.md preregistration (invalid items, `preregistration.md` line 189) | | |
| 71 | Variance draft: p (disagreement) 0.15–0.30, ρ 0.3–0.5 [H]; FLORES per-sentence SD 8–15 chrF++. MDE: MGSM 7–15 pp, IFEval 4.7–10 pp, MMLU-ProX 4.3–9.4 pp, FLORES 0.7–1.7 chrF++; floors 5–8 pp, 3.3–5.5 pp, 3–5 pp, 0.5–0.9 chrF++ | `drafts/review-e0-e2-v1.md` §Power | yes (read) | not in review | recomputed from the stated formula with z + 0.84 = 2.80: floors reproduce; upper MDE ends do not (MGSM 6.9–11.5 pp, IFEval 4.7–7.8, MMLU-ProX 4.2–7.1, FLORES 0.7–1.3). Superseded by the preregistration SDE table (checked by R2) | none in spec-final quotes these draft ranges; preregistration Q2.3 "7–15%" is a different figure | | |
| 72 | Planner applicability per model and exclusion reasons: Fast-dLLM v2 and Nemotron (block), LLaDA (pure diffusion), Dream (full canvas), tiers, and the in-harness flag. Excluded: planners needing training; extra forward passes; model-specific; theory only; early exit as a separate axis. Excluded planners: dSpark, D2F, UPO, dUltra, TIPS, ADJUST, CoDD (need training); RPS, LookUM, DARD, APD (extra forward passes); OBA, PACE (model-specific); Prophet, C⁴ (early exit). Excluded models: SDAR-8B-Chat, LLaDA-1.5, LLaDA2.x-mini, DiffusionGemma, DreamReasoner-8B, dParallel, SDAR 1.7B/4B, LLaDA-MoE | `decisions/01` §5 (applicability table, copied from `drafts/questions-v3.md` §6); `decisions/03` §1 "Excluded" | yes (decision files) | not in review (R3 §3.5: PARD grouping mapping does not hold) | agent-judgement cells are [proposed]; the table is a copy, so the source is the decision file | spec.md §6 and §12 (the planner list); open-decisions (PARD mapping, X14) | | |
| 73 | PARD (leftmost accepted prefix): PARD applies the same confidence, margin or entropy criteria but unmasks only the leftmost accepted prefix; if the prefix is empty, it unmasks the leftmost masked position | 2607.24306 intro (lines 54–58 of the extracted text) and the rule text in the section on arbitrary-order samplers (beside Proposition 2; the erratum in `decisions/01` §5 cites §3) | yes (intro and rule text read; the section number to be re-checked on the rendered page) | R3 item 3.4: §3 | consistent with the erratum (§3 region); not fully resolved on the rendered page | `decisions/01` §5 erratum; open-decisions (X14) | | |

---

## 5. Deviation-log proposals: summary

- P23 (Claude run configuration), P24 (Dream top-k 50), P25 (LLaDA reason), P26 (operating points), P27 (AR partner): full replacement rows are in §2.
- P28: revision-log header (§2, P28).
- P29: rows 9, 10, 11, 15, 17, 18 read correctly; no change.
- Part 2 header and the empty table: no change.

---

## 6. Cross-file effects (for the other tasks)

Names and IDs other tasks must use:
- Row numbers in `paper-numbers-check.md`: 5, 8, 9, 11, 12, 13, 33, 38–41, 45–49, 62–73 and C1–C5. Use the same numbers.
- Planner names: `DUS`, `SetCommit (selection only)`, `PARD`, `Entropy-Valley` (2608.22274). Keep the paper names.
- Open-decision IDs: OD-4 (Nemotron revision not pinned), OD-11 (FLORES dev 997), OD-14 (Dream top-k 50).
- Wording: say "adjacent or isolated co-decoded tokens" for DUS/SetCommit evidence, not "broken words".

| ID | File and location | Current text (short) | Needed change | From |
|---|---|---|---|---|
| X1 | `spec-final/spec.md:318` | "they had no English output" | Fayyaz: English is the source in the 25-language run; WMT23 de→en gives English output | row 13 |
| X2 | `spec-final/spec.md:377` | "dInfer reports 10× over Fast-dLLM from systems work alone" | algorithmic and system changes together (D6) | row 38 |
| X3 | `spec-final/spec.md:378` | "Uno ... argues that a practical dLLM has to beat a speculative AR" | "practical acceleration should be evaluated at realistic batch sizes" (D6) | row 39 |
| X4 | `spec-final/spec.md:348` | "Kim et al. report LLaDA throughput stops growing with batch" | block-wise LLaDA with dual cache plateaus near batch 8 at prompt length 128 | row 40 |
| X5 | `spec-final/spec.md:348` and `:351` | Peng "ahead of AR only up to batch 2 ... or 4"; "supports the Fast-dLLM v2 report over Peng's on the same pair" | Peng's pair is Fast-dLLM v2-7B vs LLaMA3.1-8B-Instruct; ours is Qwen2.5-7B-Instruct; "same pair" is wrong | row 5 |
| X6 | `spec-final/spec.md:513` | "(DUS 2506.19037 Table 11; SetCommit 2610.31120 Fig. 3)" | spacing and GSM8K accuracy, not broken words | row 45 |
| X7 | `spec-final/spec.md:492` | "random grouping can beat confidence grouping (reported by agent, unverified: 2608.25505 §6.2; ParallelBench)" | ordering axis; §6 of ParallelBench; base models in 2608.25505 | row 46 |
| X8 | `spec-final/spec.md:798` | "only Entropy-Valley (2608.22274) compares planners outside English, in en-zh translation" | reveal-order diagnostic on EnZh; "only" from a non-systematic search | row 49 |
| X9 | `spec-final/spec.md:820` | "the authors' control Nemo-FT is not published" | results published in Table 1; checkpoint not stated | row 48 |
| X10 | `spec-final/spec.md:258` | "reported by a project document, `vault/50-maps/open-questions.md`" | cite `vault/90-attachments/main_idea.pdf` Tabla 1 | row 62 |
| X11 | `spec-final/spec.md:836` | "Nemotron's Spanish ability is unreported" | R3: no search behind it; remove or mark as hypothesis | review §3.5 |
| X12 | `spec-final/spec.md:791` | "96 of its first 100 questions match GSM8K" | still unverified (dataset not in repo) | row 27 |
| X13 | `spec-final/open-decisions.md:173` | "FLORES+ splits and sizes are unknown until access is granted" | the 1012 and 997 figures have a source (agent note); mark as unverified until HF is checked | row 63 |
| X14 | `decisions/01` §5 erratum (PARD "§3") and `spec-final/open-decisions.md` (PARD grouping mapping) | "contiguous prefix; mapping unverified" | the rule text is in the §3 region of 2607.24306 (to re-check on the rendered page); R3 says the grouping mapping does not hold; the planner-naming owner decides | rows 72–73 |
| X15 | repo line references in other spec files | "manifest.py:87"; "plan.py:13" quote; "run_ladder at speed/ar.py:351" | `run_ladder` is at `src/dllm_planners/speed/ar.py:351` (checked); `bench/plan.py:13` holds the quote (checked); the manifest file is `src/dllm_planners/trace/manifest.py` (line 87 is the driver field, not in `runs/`). The owner should check which reference the spec means | row 58 |
| X16 | `datasets/es-handwritten-v1.jsonl`, `source` field | `source: hand-written` | the author is Claude Code (`author: claude-code-draft`); `datasets/README.md` says so. The `source` value is misleading | row 67 |

---

## 7. Could not check

- External sources, not in the folder or the repo, and no network access in this pass: DreamLM issue #56 and #84 (rows 17, 18); the Dream `eval_instruct/eval.sh` (row 18); Llama 3 and Llama 3.1 model cards (rows 25, 69); GSM1k 2405.00332 (row 26); the LCB paper 2406.20052 (row 42); McHugh 2012 (row 44); NVIDIA L4 datasheet (row 36); HF dataset revisions, licences, gating and split sizes (rows 27–29, 56, 63); the MGSM and MMLU-ProX papers (row 55).
- Tools and code not in the repo: lm-eval 0.4.13 YAMLs and the task names (rows 35, 64, 65); the official LLaDA `generate()` and Dream `_sample` (rows 19, 21); the EVAL.md of LLaDA (rows 11, 25).
- Planning arithmetic that needs token counts or timing data not in the repo: rows 30–32, 34, 59, and the IFEval cost (row 31).
- Keyword-only checks, which cannot confirm an absence: rows 50, 51, 53, 54; row 52 is the literature README's own search result.
- Formula source for the FLOP estimate (row 37): no implementation found in `src/`.
- Row 22's "position 0 forced by the AR head": not found in the PDF text; remote code not in repo.
- The garbled LLaDA Table 8 and Nemotron Table 5 were checked on rendered pages; Fast-dLLM v2 Fig. 4 and 2512.09106 Table 4 likewise; the DUS Table 11 was checked on a render. All other PDF claims were checked on extracted text.
- Whether the PARD rule sits in §3 or §4 of 2607.24306 (row 73): the two-column extraction is ambiguous; re-check on the rendered page before the erratum wording is final.
- None of the Task 5 verdicts has been checked by a human.
