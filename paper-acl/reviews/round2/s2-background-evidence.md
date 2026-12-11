# Section 2 (Background and Related Work): evidence check, round 2

Summary (five lines):
1. Round-1 items: 14 closed, 2 partly, 0 not closed. The Makarov window, the planner definitions, Xu's unit and Fast-dLLM v2 result, and Su's omission are fixed.
2. All 16 quoted numbers match the PDFs (`check.py`: 3,986 entries, 0 problems), and all 37 cited keys are in `custom.bib`.
3. New MAJOR: L71 gives NLD only its 300B joint stage, as "how much they train after that start". It leaves out the 1T pure-AR stage, which Section 6 states, and the 45B joint SFT.
4. Still MAJOR: Ni et al. is cited for "lose accuracy" away from left-to-right, but their Fig. 3 says arbitrary order is "competitive in single-shot settings (k = 1)".
5. The rest is MINOR wording and consistency, plus one wrong column label in `round1-additions.md`. No human has reviewed any of this.

Sources: pymupdf text of the local PDFs (Makarov, PARD, NLD, Fast-dLLM v2, Fayyaz, Lee) and of the arXiv and Anthology copies saved by the reading-log runs (Xu, d3LLM, dParallel, Mix-FT, Su, Vu, Kim, Ni, Rivera, NBDiff). L = line in `02-background.txt`.

## 1. Closure of round-1 items

| Item | Status | Evidence |
|---|---|---|
| R26 order claim | partly | Split by paper (L53-55), but Ni is still cited for "lose accuracy" (L54). See M2. |
| R29 Makarov condition | closed | L58 gives the 128-token window and their default-window numbers (Table 6: 84.8, –, 86.7). |
| R31 "same square" | partly | L59 "We repeat their square" conflicts with Section 5 L108 ("we do not call it a replication"). At window 8 Makarov ran only two of the four cells. |
| R11 Top-k scope | closed | "current window" (L18) |
| R9 Threshold fallback | closed | L17 |
| R8 "every planner" | closed | L14 and the caption |
| R6 NLD joint training | closed | L10 (see M1) |
| R4 caching citation | closed | L8 |
| R19 CoDiLA | closed | L42 |
| R22 Xu unit | closed | "of the outputs" (L45) |
| Xu on Fast-dLLM v2 | closed | Xu App. D.2: block 32, τ = 0.9, sub-block 8, which is our \thr |
| R25 tokenization vs order | closed | L48 |
| R38 matched accuracy | closed | L66 |
| R40 d3LLM English | closed | The PDF evaluates GSM8K-CoT, MATH, HumanEval and MBPP; add this to `group3-reading.md`. |
| R42 Su omission | closed | L72 (see m3) |
| R44 Section 6 scope | closed | "what one conversion cost" (L74) |

## 2. Numbers (all 16 checked in the PDFs)

| Keys | Values | Source | Verdict |
|---|---|---|---|
| lit.xu.sbc, .fdv2, .outputs | 25.63; 8.08; 359 | Xu Table 5 (Dream, ASSET, parallelism 4: 92/359); Table 13 "32 8 29 (8.08%)" | OK |
| lit.pard.vsconf, .l2rgap | 4.4; 0.5 | PARD Table 1, Fast-dLLM v2 averages: PARD 66.3, Confidence Parallel 61.9, AR 66.8 | OK |
| lit.makarov.order, .par, .window, .thr, .pard | +5.3; −1.9; 128; 84.8; 86.7 | Makarov Table 2 and Table 6 (window 8 = sub-block, per the caption) | OK |
| lit.fayyaz.* (4 keys) | 200; 25; +0.65; 20 | Fayyaz Sec. 5 | OK |
| lit.fdv2.tokens | 1.31 | App. A.1, 7B. The loss is "masked-token-only cross-entropy" (App. A.3), so "a diffusion objective alone" holds. | OK |
| lit.nld.stage2 | 300 | NLD Sec. 5.1 | value OK, context incomplete (M1) |

I recomputed the worked example in L21; all four commit sets are correct.

## 3. New or remaining problems

**M1 (MAJOR).** L71: "The two models we study differ in how much they train after that start: \fdv ... 1.31 billion ... and Nemotron-Labs-Diffusion 300 billion ...".

NLD Sec. 5.1: "start from the pretrained Ministral3 base models ... 1T tokens in Stage 1 (pure AR) and 300B tokens in Stage 2 (joint)". Sec. 5.2 adds 45B tokens of joint SFT. Section 6 L71 states the 1,000B, so the two sections disagree. The keys `lit.nld.stage1` and `lit.nld.sft` are registered but unused. The figures are stated for the family, not per size (group1 Surprise 6). And the paper studies four models, not two.

Fix: "The two dLLMs we study that start from an AR model differ in what they train after that start: \fdv about 1.31 [[lit.fdv2.tokens]] billion tokens with a diffusion objective alone; the Nemotron-Labs-Diffusion recipe 1,000 [[lit.nld.stage1]] billion with the AR objective alone, then 300 [[lit.nld.stage2]] billion with both objectives and 45 [[lit.nld.sft]] billion of joint SFT for the instruct models (stated for the family)."

Before adding the 45B to Section 6 as well, confirm that our checkpoint is the instruct one. The HF id `nvidia/Nemotron-Labs-Diffusion-3B` has no `-Base` suffix, and the vault note `2026-12-01-training-data-nemotron-fastdllm.md` lists both cards.

**M2 (MAJOR, carried over).** L54: "... and lose accuracy as they move away from it \citep{zhao2026anyorder,ni2026flexibilitytrap}". Ni's Fig. 3: "arbitrary order is competitive in single-shot settings (k = 1)".

Fix: "... lose accuracy as they move away from it \citep{zhao2026anyorder}; restricting LLaDA to left-to-right order raises Pass@k on math and code but not single-sample accuracy \citep{ni2026flexibilitytrap}."

**m1.** L53, "puzzles and planning". Kim et al. test logic puzzles (Sudoku, Zebra) and also report adaptive-order gains on LLaDA code and math (abstract, Table 4). "Planning" names their inference strategy, not a task. Fix: "on logic puzzles such as Sudoku, and on LLaDA's code and math".

**m2.** L59. Fix: "We run their square at this window on MGSM in English, extend it to Spanish, ...". This matches Section 5.

**m3.** L72, "keeps multilingual ability". Su's Table 3 says "retains substantial", compares against SDAR rather than the AR source, and Section 6 L82 already says "substantial". Fix: "retains substantial multilingual ability".

Not in the log: the same table reports Fast-dLLM-v2-7B multilingual scores (MMMLU-lite 51.5, INCLUDE-lite 45.1). That is a prior non-English evaluation of our main model; log it and consider one clause.

**m4.** L18, "only at the frontier". \pard commits a run past the frontier. Write "only from the frontier", as in L20 and the caption.

**m5.** L45, "With one model ... of a benchmark". Name Dream-7B-Instruct and ASSET.

**m6 (carried over).**
- L43: "We know of two studies".
- L46: Lee's count is "a proxy ... rather than a verified error label".
- Caption: Fast-dLLM v2 uses threshold 1 in its main tables and 0.9 only for speed (its Sec. 4.1-4.2).

**m7 (log only).** `round1-additions.md` calls the "12" column "tokens per commit step". In Makarov Table 6 it is "Ahead" (% of VANILLA commits ahead of the frontier). The text is unaffected; correct the log.

Checked OK:
- Rivera: "points to confidence-based demasking as the core faulty mechanism".
- Vu: "outputting English rather than the target language".
- "Saves pretraining": NBDiff, and NLD ("To speed up pretraining, we start from ... Ministral3").
- dParallel, d3LLM and Mix-FT use English data only.
- Fayyaz's "need" is their own wording.
- Makarov's conclusion matches their abstract.

## 4. Consistency

- NLD tokens: Section 2 against Section 6 (M1).
- Su: Section 2 "keeps" against Section 6 "keeps substantial" (m3).
- Makarov square: Section 2 "repeat" against Section 5 "not a replication" (m2).
- Makarov and PARD numbers are identical in Sections 2 and 5. "English text or code" matches the introduction (L29). "Evidence ... in English" matches the abstract and the introduction.
- Section 7 L9 writes "languages that need more tokens", but Fayyaz's x is tokens per word, as Section 2 says. That is Section 7's to fix.
