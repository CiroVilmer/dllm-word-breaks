# Section 3 (Experimental Setup), evidence check, round 2

Summary:
1. `analysis/check.py`: 3,986 entries, 0 problems. All 21 numbers I recomputed match.
2. Round-1 items: 13 closed, 2 partly closed, 1 not closed (the pilot sentence, which my own round-1 fix made wrong).
3. BLOCKERs: the pilot did not set the caps or the batch size; "frozen preregistration" contradicts Appendix A.
4. MAJORs: the stated tokens-per-pass definition misdescribes NLD Top-k; the checkpoint plan does not make the label exploratory; batch composition is missing.
5. Abstract, introduction, conclusion and limitations agree on every shared number.

Paths are relative to the worktree root.

## Closure

| Round-1 item | Status | Evidence |
|---|---|---|
| Registration sentence | closed | l. 80-81 separate the preregistration from the checkpoint plan. The pooling is already in the 6 November plan (167f768). See N2 and N4. |
| Unlisted deviations | closed | App. A items 3, 10, 11, 12 |
| Cost definitions | partly | Both definitions given; N3. "Passes per answer" (S7, prefill included) is not defined anywhere. |
| 4,000 resamples; unpaired single cells | closed | `c2.*` now use 10,000; App. A item 13 |
| Methods facts | closed | l. 41, 46, 49, 62; IFEval_es in App. l. 657 |
| Extractor size | closed | l. 55; (158+24−3)/200 = 89.5 |
| Captions name the extractor | closed | Every MGSM-accuracy caption checked |
| Biderman citation | partly | Behaviour no longer attributed; reading log still "no" |
| Pilot overclaim | not closed | N1 |
| AR-control confound, LLaDA scope, LLaDA blocks, word-break rule, pooled weighting, "diffusion alone", cp4 timing | closed | l. 7, 39, 49, 61, 62; App. A |

## New problems

**N1 BLOCKER, l. 48, "a pilot ... set the token caps and the batch size".** The caps were fixed before the pilot. `deviation-log.md:267` (2 November) says "MGSM cap 512 (the pilot may lower it to 384)", the `cp0-pilot-*` configs already use 512/128/1280, and no file records the 384 rule being applied. Batch size 16 came from a memory check on the 16 longest prompts of the full IFEval file, run before the pilot decodes (`prompt-final.md:176`; `checkpoint-0/RESULT.md:24`). Fix: "A pilot of 50 pairs per benchmark, held out from every analysis, gave the variance for the power calculation and the outputs on which we audited the detector. The caps were fixed before it, and the batch size came from a memory check."

**N2 BLOCKER, l. 80, "The frozen preregistration".** Appendix A says "approval line ... left blank" and "We cannot show a frozen version". Git shows that the file has not changed since 12837fa (2026-11-02 23:54 −0300). Fix in both places: "the preregistration of 2 November, unchanged since then, although its approval line names no version".

**N3 MAJOR, l. 68-69.** The passes "that committed them" are not NLD's denominator, which is `nfe_to_last_content`. For PARD and all fine-tune cells the two counts agree on every item. For NLD Top-k they differ in 57-82% of items. Section 4 prints 1.77/3.32 (es) and 1.81/3.38 (en); the stated definition gives 1.85/3.43 and 1.86/3.45. Fix: recompute, or add "with the passes up to the last answer token as denominator, which for Top-k also counts passes that commit no answer token".

**N4 MAJOR, l. 82 (App. l. 58-60), "the registration makes that label exploratory".** This holds for preregistration Q3a.2. The checkpoint plan makes the label exploratory only on *failed* validation (`prompt-final.md:127-131`, unchanged since 167f768), and `table37.csv` publishes `label=yes, exploratory=false, unvalidated`. Appendix A's "Both documents ... make the contrast exploratory" and "The code applies the plan" are therefore wrong. Fix: "The preregistration makes the contrast exploratory without a passed validation; the checkpoint plan labels it Yes, unvalidated; we follow the preregistration."

**N5 MAJOR, l. 74-75.** The paragraph leaves out batch composition. Two NLD PARD runs of the same 200 Spanish MGSM items, batched differently, score 85.5 and 83.5, with 8 correctness flips (App. l. 690-693; Limitations "Runs differ"). Section 7 reads two-point differences against that variation. Add: "and on batch composition: two NLD runs of the same items differ by 2.0 points".

**N6 MINOR, l. 69 and 73.** "The first experiment" is not defined. Add "(Fast-dLLM v2, Qwen, LLaDA)".

**N7 MINOR, l. 80-81.** Q3a.1 and Q3a.2 are each a family of five: write "each as a family of five". For the score contrast, "rise" should be "change". Also add "and the IFEval exclusion" (App. A item 12).

**N8 MINOR, l. 41.** The 45.8/30.0 truncation rates are on the 1,625 word-break pairs. On all 1,653 pairs they are 46.6/31.1. Say which set.

**N9 MINOR, l. 75.** "In the pilot" should read "on 48 MGSM pilot items".

**N10 MINOR, l. 53.** "use it" should read "use it by default": Section 6 also scores them with the final-answer extractor.

## Recomputed

- Multi-token shares, from the tokenizer and the FLORES+ file. Qwen: 8,627/25,829 and 1,298/21,971. NLD: 20.0 and 6.7. Ratios: 5.7, 3.0 and 9.1.
- Truncation: 45.8 and 30.0.
- Qwen word-break rates: 0.17 [0.13, 0.21] and 0.24 [0.11, 0.41].
- 28 excluded pairs.
- Replicate: 400/400. Batch identity: 4/48 and 14/48.
- SE 0.653: the 90% interval is 2.15 wide, more than 2, so "No" was out of reach.
- NLD PARD tokens per pass: 2.290/2.427 (mean of per-item ratios) and 2.248/2.333 (ratio of sums).
- IFEval share of words: 66-80%.
- The machine split, from `launch-env.txt`.
- Caps, batch sizes, τ, block sizes, n and the LLaDA subsets, from the configs.

## Neighbours

Shared values and wording agree. N4's attribution reappears in the introduction, the conclusion and Limitations 1. N5 is stated in Limitations but missing here.

Could move to the appendix: the preregistration details in l. 80 and the batch-identity counts in l. 75.
