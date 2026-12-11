# Response, Section 8 (Conclusion) and Limitations, round 1

Files revised: `sections/08-conclusion.tex`, `sections/09-limitations.tex`. `\label{sec:conclusion}` and `\label{sec:limitations}` kept; the Limitations stay `\section*` with a numbered list (now 12 items).

Words (`keys_used.py`, which counts each `\N{}` key as one word and was run on the committed text of both files before this round; the old Conclusion is 188 by `wc`): Conclusion 188 before, 292 after. Limitations 364 before, 491 after (+35%). Both are over the budget in the brief (+10% and +25%). The Limitations are outside the 8-page count, so I let them run over rather than drop an item a reviewer listed. For the Conclusion, the content the guide and the synthesis require (the registration account, the Threshold contrast, the PARD, L2R and AR rates, the gap decomposition, NLD with fixed weights, Swahili, three practices with their reason and a credit) does not fit in +10%. If the lead must cut, the order is: (1) the Swahili sentence; (2) the clause "across extractors and planners"; (3) the "adaptive threshold" clause of sentence 2, which is also in Limitation 2.

Check: `python analysis/keys_used.py sections/08-conclusion.tex sections/09-limitations.tex --values` reports no missing key. I read every value. No TODO keys. I did not compile the whole paper (other sections are being edited in parallel). Every `\ref` I use exists: `sec:rq1`, `sec:rq2`, `sec:rq3`, `app:batch`, `app:prereg`; `\citet{fayyaz2026diffusion}` exists in `custom.bib`.

I read Sections 3 to 7 as they stand now (including the Swahili caveat, the Threshold contrast `t37thr.*`, the registered FLORES+ word-break test, the decomposition and the fine-tune checks) and wrote only what they report. The abstract and introduction were not read for this round; the lead should check that they now agree with the Conclusion (the abstract still said "lies in the model", "matches its autoregressive mode", "saves fewer forward passes outside English" in the copy I saw).

## A.0 recurring fixes that touch these sections

| Fix | Status |
|---|---|
| X1 registration | Done. Conclusion: "a contrast fixed before the main runs and exploratory until the detector is validated" (the guide's short form). Limitation 1: "our registration keeps the label of the main contrast exploratory". Limitation 12 for the late and unfavourable registrations. No "registered test" anywhere. |
| X2 equality | Done. Conclusion: "we detect no change in MGSM accuracy (+4.5 [-2.5, +11.5])" and "so most of the gap is not a cost of parallel commits" with the interval of the interaction. Limitation 7 states that three null intervals each allow five points or more, "so none shows equality". |
| X3 "removes" | Done. Conclusion gives PARD 0.42, L2R 0.21 and the AR model 0.17 per 100 words; no "removes". Limitation 12 names the registered FLORES+ word-break test (PARD breaks more than L2R, +0.47). The excess over English with its interval (+0.33, +0.16) is not in the Conclusion for lack of room; the rates carry the point. |
| X4 "joint training" | Done. Conclusion: "with the weights fixed diffusion decoding changes the gap of NLD-3B by -0.5 [-6.0, +5.5]". Limitation 10 says the NLD comparison tests the decoding mode, not joint training. The converted-versus-jointly-trained reading is not stated in either section (the guide keeps it in Section 6 only). |
| X5 Swahili | Done in the Conclusion (one clause, with the length-cap caveat). |
| X6 machines | Done in Limitation 6, listing the three crossings (arms against plain Top-k, order effects, Qwen anchor against the confidence rows). The Conclusion does not use a cross-machine number except the arm-versus-placebo contrast, which is within one machine (Section 5 leads with it). |
| X8 "in the model" / "planner ruled out" | Done. No sentence says the gap "sits in the model" or that the decoder is ruled out. Conclusion uses the Section 6 wording: the gap is there with one token per pass, so most of it is not a cost of parallel commits. The "what remains relative to L2R" phrase is not used verbatim, because the Conclusion states the measurement (L2R gap 18.5, PARD adds +1.5). |
| X9 order mechanism | Done as the guide decides: the measurement is stated (almost all breaks that remain under one-per-word fall on words with no pieces committed together) and the reading "pieces committed out of order" is marked "we read this as ... a hypothesis". The slogan "the cause is local" is gone. |
| X10 resamples | Not mine. Limitation 5 says intervals cover item sampling only. The `c2.*` exception (4,000 resamples) is Section 3's to state; see C3 below. |
| X11 two definitions | The Conclusion does not use tokens per pass of NLD or the fine-tune. The one tokens-per-pass comparison (PARD against Threshold, Spanish, 1.76 and 1.71) uses the pooled-ratio keys of experiment 1. |
| X13 extractor | The Conclusion says "across extractors and planners" for the widening range. Limitation 4 names the extractor disagreement and the range of the widening; the clause that Section 7 uses the final-answer extractor alone was cut for length (Section 7 says it). |
| X14 credit | Fayyaz et al. credited in practice 1 (they report that decoding cost differs by language; `bib/group3-reading.md`, as Section 7 uses it). Makarov et al., Hou and Kwok, Xu and Cai are not cited in these sections (credit is in Section 5 and Section 2). |
| X15 fixed k | Done. Conclusion sentence 2 and Limitation 2 (moved to second place). |

## A.8 Conclusion

1. **B, X1, "passes a registered test": done.** "a contrast fixed before the main runs and exploratory until the detector is validated", with `t37.pooled.est` and `.ci`, and "With Fast-dLLM v2" in the first words. "Pooled over three benchmarks and positive in each" was not added (no room; Section 4 says it).
2. **B, X3, "removes both mechanisms": done.** Rates 0.42, 0.21, 0.17 (`wb.pooled.pard.es`, `wb.pooled.l2r.es`, `wb.pooled.qwen.es`). The per-multi-word clause of 8n is not used.
3. **B, X8, "sits in the model": done.** Sentence removed; the weights-or-attention clause is in Section 6, not repeated.
4. **B, X4, "joint training did not": done** (see A.0).
5. **B, saving "shrinks in languages that cost more tokens": done.** Replaced by the count of languages (nine of ten) and the Swahili exception. I did not write "smallest in Bengali" or the token-cost tendency, because Section 7 now says the relation is imprecise and the Conclusion has no room for the intervals.
6. **M, "the cause is local" (X9): done** (deleted; measurement plus labelled reading).
7. **M, "five times": not used.** I wrote no exposure ratio at all, to save room. `fert.qwen.ratio.multi` (5.7) was in my first draft and was cut; it is the key to use if the lead wants one sentence on exposure ("Spanish has 5.7 times as many multi-token words").
8. **M, "the decoder is not where the remaining gap comes from": done.** "L2R, with one token per pass, leaves a Spanish MGSM gap of 18.5 points, and PARD adds +1.5 [-2.0, +5.5], so most of the gap is not a cost of parallel commits." The FLORES+ Q2 (+0.23 [+0.10, +0.36], below the threshold) is not in the Conclusion (no room; Section 6 reports it). I used the decomposition interaction (`gap.fdpard.i.std`) instead of the review's L2R-minus-PARD +0.72, because Section 6 now builds its argument on the decomposition.
9. **M, scope of the conversion claim: partly done.** "gap exceeds its source model's by +10.0 to +16.5 points across extractors and planners." The IFEval and FLORES+ scope (not distinguishable from zero; a preamble habit) is not in the Conclusion; it is in Section 6. The range endpoints are `gap.fdl2r.extra` (L2R, final-answer extractor) and `decomp.mgsm.gpard` (PARD, standard extractor); the other two cells lie between (+13.0 and +15.0).
10. **M, "a small fine-tune recovers part of it": done by deletion.** The Conclusion no longer mentions the fine-tune (the first draft had "raises tokens per pass in both languages, and its registered checks do not rule out a quality loss"; cut for length). If the lead wants it back, those 13 words are safe: `ft.dtpf.m2-m1.es.*` and `ft.dacc.m2.en.*` support them. No `ft.gap.*` key exists, so "recovers part of it" cannot be written.
11. **M, X15: done** (sentence 2).
12. **M, "as our automatic detector counts them"; name Fast-dLLM v2: done** (first sentence). LLaDA and NLD-3B show the same sign: not in the Conclusion (Limitation 3 no longer mentions LLaDA; see item 2 of A.9 below).
13. **M, practice 1 "before calling it faster": done.** Reworded to "Evaluate in more than one language, as Fayyaz et al. do for cost, since the Spanish excess does not show in English". "Faster" is gone. The wall-clock caveat is in Limitation 9, not in the practice.
14. **M, practice 2, passes per word: not done (dropped).** I replaced the practice with the grouping-rule result because the passes-per-word advice rests on a hypothesis in Section 4 and on point values without intervals (`fpw.mgsm.thr.*`: 0.81 English, 1.27 Spanish). If kept, it needs a passes-per-word column in Table 4 (see requests) and "per word, or per character for unspaced scripts".
15. **M, practice 3: done.** "Report a validated word-form check next to accuracy, because OPW cuts breaks and we detect no change in MGSM accuracy (+4.5 [-2.5, +11.5])".
16. **m, decoder recommendation and magnitudes: done.** "Try a frontier planner when words break, since PARD has 0.42 Spanish breaks against 2.53 for Threshold at similar tokens per pass." Each practice now follows from a result.

## A.9 Limitations

1. **B, item 10: done** (new item 3). "Word form was measured in Spanish and English only", the word definition does not apply to Chinese, Japanese or Thai, and the eleven-language analysis has no word-form outcome. The detector's dictionaries for other languages are not mentioned (not in the body).
2. **M, item 1 (detector): done** (item 1). Constant error cancels; one that grows as outputs degrade does not; the AR rates (0.17, 0.24) and the stricter Zipf threshold (+8.12) "bound false alarms, not recall". Not done: the Zipf and placebo numbers beyond +8.12, the Qwen per-multi-word contrast (0.48 against 3.91; no key `c2.pooled.qwen.*`), and "the sheets cannot estimate recall: 50 unflagged words against 400 to 800 planned" (no key, and Appendix B does not state the sheet sizes; see "For the appendix").
3. **M, item 2 (extractors): done** (item 4). 27 of 200 Qwen English outputs, 79.0 to 89.5; the range of the widening; the sign, not the size. "Section 7 uses the final-answer extractor alone" was cut for length; Section 7 says it, and the lead can add one clause.
4. **M, item 3 (seed): done** (item 5), with the measured scale: two runs of the NLD-3B configuration differ by -2.0 points of Spanish MGSM accuracy (`ft.m0repro.dacc.es`, Section 7). I wrote "so differences of about two points are within run variation", which is a reading of one measured pair, not an estimate of the run-to-run standard deviation. The batch-size identity numbers (`batchid.*`) are in Section 3 and were cut here. The cause of the M0 difference is not stated, because the registry note and the review disagree (see "Open").
5. **M, item 4 (machines, X6): done** (item 6). Arms against plain Top-k, order effects (+7.25, +8.50), Qwen anchor against the confidence rows; "possibly including a machine difference of unknown size". The 4-of-48 Spanish identity under batch size is not repeated.
6. **M, item 5 (widths, not "a few points"): done** (item 7), by intervals instead of widths: OPW accuracy [-2.5, +11.5], L2R minus PARD [-2.5, +5.0], NLD-3B gap change [-6.0, +5.5], "each allow five points or more, so none shows equality". I did not state the widths of "plus or minus four to seven", which would be my own arithmetic.
7. **M, item 7 (fixed k, X15): done** (item 2, moved up). k = 4 with 12.0% Spanish MGSM accuracy; Threshold rise +0.16 [-0.20, +0.49], "inside our margin"; "read +7.75 as forced parallelism, not a deployed decoder". The Spanish excess already present at one token per step is in Section 4 and was cut here.
8. **M, item 8 (families): done** (item 10). Lists size, source model, data, recipe, tokenizer, window, batch size, extractor; asymmetric references; "tests the decoding mode, not joint training". The numbers for tokenizer (20 against 33%), window and batch size are not given: Table 1 says the NLD-3B tokenizer share is "not measured", and the 20% figure appears only in `fert.nld.*`, which no section uses.
9. **M, item 9 (fine-tune): done** (item 11). One seed, one task, protocol never frozen, checks that do not rule out a quality loss, held-out loss did not fall, no M0 at a lower tau. "M2 differs from M1 in loss", "no Bengali" and "in-domain prompts" were cut; Section 7 says them.
10. **M, missing limitations:**
    - Passes are not time: done (item 9), with the Appendix C pilot numbers (1.00 and 0.69 at batch size 16, 48 items, one repetition).
    - Section 6 registration came after PARD was observed; unfavourable registered outcomes: done (item 12). It names the FLORES+ word-break test (+0.47). The fine-tune verdicts are in item 11. The cp4 preregistration's list of unreported registered items (FLORES+ Q2, IFEval decomposition) is not repeated, because Section 6 now reports them (Q2 and `decomp.ifeval.*` are in Section 6 and its table).
    - One tau and one block configuration: not in the final text (cut with the second sentence of item 12). Section 5 says "We ran only tau = 0.9". Restore it if there is room: "We ran one tau and one window per model."
    - Boundary prediction 86.7%: done (item 8).
    - Run-to-run variation: done (item 5).
    - Pointer to the deviations: done (item 12, Appendix A).
    - AI assistance: not a limitation item; see "For the human author", E1.
    - The ARR rule that each fact first appears in the main text: every number used here is in Sections 3 to 7 or Appendices C and E (`clock.*`, `r3.token.es`, `t37tau2.pooled.est`, `wb.pooled.qwen.*`). `t37tau2.pooled.est` and `r3.token.es` appear only in the appendices.
11. **m, item 6 (two languages): done** (item 3), apart from "LLaDA shows the same sign", which I cut. Section 4 reports it.

## A.11 Whole paper

1. **M, page limit.** Not closed by me. The Conclusion is 104 words longer than before. The Limitations do not count toward the 8 pages.
2. **M, AI-assistant disclosure.** Not written in the paper, as the brief says. See "For the human author".
3. **m, ethics section.** Not written (not in my task). The licences the reviewer lists are in the "Open" list below.

## Part C

Nothing in these two sections restates the registration beyond the short forms of the guide ("a contrast fixed before the main runs", "our registration keeps the label of the main contrast exploratory", "we wrote the plan of Section 6 after the PARD accuracy was known"). The full account is Appendix A's job. The Conclusion does not cite the Holm family, the margin or the pilot. Limitation 12 does not list the deviations; it points to Appendix A.

## Table and figure requests

None for these sections. For Table 4 (Section 4/5, not mine): a passes-per-word column (`fpw.mgsm.{k1,thr,pard,l2r,qwen}.{es,en}`), if the lead wants to keep the "passes per word" practice.

## For the appendix

- Appendix B (validation status): state the sheet sizes and what they can estimate. The reviewer 8e gives 50 unflagged words per language against 400 to 800 planned (`spec.md:665`, not verified by me); no key exists. Limitation 1 would then be able to say that a labelled sheet could not estimate recall well.
- Appendix C (batch): add the batch-identity cells the main contrast uses (`batchid.k1.*`: 16 of 100; `batchid.k4.*`: 8 of 100; `batchid.qwen.*`), as 8e asks, so Limitation 5 can point to them.
- Appendix A, deviation 5, must list the three cross-machine comparisons of Limitation 6 (arms against plain Top-k, confidence against frontier cells, Qwen anchor against confidence rows).
- Appendix H (compute): see C1 below.
- The tokenizer share of NLD-3B (`fert.nld.es.multi` 20.0 against `fert.nld.en.multi` 6.7, ratio 3.0) is registered and unused; Limitation 10 could carry it if Table 1 reports it.

## TODO keys

None.

## Open for the human author

1. **Length.** The Conclusion is over the +10% budget by 104 words, for the reasons above. Decide what to cut (order in the first paragraph of this file).
2. **The fine-tune is not in the Conclusion.** Decide whether the Conclusion should carry it (13 words available in item 10 of A.8).
3. **Limitation 4.** The clause that NLD-3B and all of Section 7 use the final-answer extractor alone is not in the Limitations; add it if you want the list to carry it.
4. **Cause of the 2-point M0 difference.** The review says batch composition (Spanish and English batched together in one run, apart in the other, `results/ft-es/checkpoint-1/RESULT.md`); the registry note says the two runs differ in code revision and spec. Limitation 5 states only the size. A human must say which is right before the text can name a cause.
5. **Reviewers' claims I did not use because the logs do not support them:** Xu and Cai's sub-block result and Makarov et al.'s window remark (Limitation "one tau and one block configuration" would cite them; they are not in my reading); the 4,000-resample exception; the sheet sizes.
6. **Licences and ethics (A.11 item 3).** MGSM CC-BY-SA-4.0, FLORES+ CC-BY-SA-4.0 (gated), IFEval Apache-2.0, IFEval_es CC-BY-4.0 are the reviewer's reading of `src/dllm_planners/data/benchmarks.py`. I did not verify them, and the paper promises per-item release, so the gate on FLORES+ text needs a decision.
7. **ARR scope rule.** The Limitations introduce no result that the body or an appendix does not report. Two numbers appear only in appendices (`t37tau2.pooled.est`, `r3.token.es`); the ARR rule says the limitations may discuss only the main content, so a strict reading would move one sentence about each into Sections 4 and 5.

## For the human author: Responsible NLP checklist (C1, C3, E1)

The answers below come from the paper, the generated keys and the reviewers' findings. No human has checked them. Software versions are the reviewer's (8a); they must be read from the run manifests before they are used.

### C1. Parameters, compute budget, infrastructure

Answer: **Yes**, with Table 1, Section 3, Appendix G and Appendix H, once Appendix H is completed.

- **Parameters.** Fast-dLLM v2 7B (converted from Qwen2.5-7B-Instruct), Qwen2.5-7B-Instruct, Nemotron-Labs-Diffusion 3B, LLaDA-8B-Instruct. Fine-tune: LoRA adapters of rank 32, scale 64 (`ft.train.rank`, `ft.train.alpha`), 49.4 million trainable parameters (`ft.train.params.m`), 676 steps of 32 sequences, three epochs.
- **Compute budget (L4 GPU-hours, wall time of each launch).** Experiment 1: 54.6 (`cost.exp1.total`). NLD-3B evaluation: 6.2 (`cost.nld.total`). Fine-tune data generation: 4.25. Adapters: 4.17 (M1) and 4.21 (M2). Fine-tune evaluation, first round: 3.89. Second round: 1.74 (`ft.cost.cp2`), which produced the FLORES+ chrF++ numbers and is missing from Appendix H today. Sum by hand: 79.06 L4-hours with the second round, 77.3 without it. No key holds the total; register `cost.total`. Not counted anywhere: the NLD-3B smoke run, the fine-tune smoke and speed runs, and the AR parity checks on the developer laptop (an RTX 4050 6 GB per the project notes; say whether any reported number came from it). The planned gap runs H2 to H4 would add about 5.3 to 5.5 L4-hours (8a's figure, from `specs/paper_gaps/`; verify). The checklist asks for all experiments, not only the final runs, and accepts an estimate.
- **Infrastructure.** Cloud virtual machines, one NVIDIA L4 24 GB each, two machines for experiment 1 (Section 3), bfloat16. Generation caps 512 (MGSM), 128 (FLORES+), 1,280 (IFEval); 512 for NLD-3B. Reviewer-reported versions to confirm: CUDA 12.8, PyTorch 2.9.1, transformers 4.57.6, lm-eval 0.4.13, sacrebleu 2.6.0 (with the chrF++ signature); also the Hunspell and wordfreq versions behind the detector.

### C3. Descriptive statistics, single run

Answer: **Yes**, with a caveat that must be written correctly.

- Every cell is one greedy run with one seed (Section 3, "Statistics"; Limitation 5). Intervals are 95% percentile bootstrap intervals over items, the two language versions of an item drawn together, resampling within each benchmark for pooled contrasts, 10,000 resamples (`t37.resamples`). None is corrected for multiple comparisons.
- Two corrections: (a) Section 3's "10,000 resamples" does not hold for the per-multi-token-word intervals (`c2.*`), which used 4,000 (`design.c2.resamples`, `numbers_exp1.py:113`): rerun or state the exception; single-cell intervals are unpaired. (b) Quantities reported as point values: tokens per pass in several tables, pass ratios, passes per word, wall-clock ratios (one or two repetitions), the `c2.*` ratios per checked word. Say "point values" or add intervals.
- The measured run difference is one pair: two runs of the NLD-3B configuration differ by -2.0 points of Spanish MGSM accuracy (Section 7, Limitation 5). Outputs of Fast-dLLM v2 differ with the batch size (Section 3, `batchid.*`). Greedy decoding on one machine was reproduced exactly for the PARD MGSM runs (400 of 400 outputs, `q.replicate.*`).

### E1. Use of AI assistants

Answer: **Yes** (the reviewers read the CFP as requiring it; I did not read the CFP). Do not put an acknowledgements section in the review version; the disclosure goes into the checklist now and into the Acknowledgements at the camera-ready. A disclosure would have to say, in anonymous wording:

1. **Tools and scope.** AI assistants were used for coding and for writing. Name the tool and models as the repository records them: Claude Code (Anthropic) for the specifications, analysis code and the paper draft; an autonomous "checkpoint worker" (recorded in `AGENTS.md` as claude-opus-5-5 at xhigh effort; confirm) that launched the GPU jobs on the VMs and wrote the RESULT and COST files; AI reviewers for the review round of this draft.
2. **What the agents did.**
   - They wrote the experiment specifications and the preregistration files (the fine-tune preregistration says "Written by Claude Code" on 2026-12-03 from a design a human approved; the others should be checked for the same).
   - They wrote the analysis code under `paper-acl/analysis/` and the number modules, and ran the exploratory analyses.
   - They launched and monitored the GPU jobs and wrote their result files ("Everything below was measured by this worker ... No human has reviewed it", `results/ft-es/checkpoint-1/RESULT.md`).
   - They drafted and revised the paper text (the paper folder's README: "Written by Claude Code in one pass (2026-12-09). No human has reviewed the text, the numbers or the analyses").
3. **What humans did, to be filled in by the authors.** Which decisions were human (the design, the title, the framing in `REVISION_GUIDE.md`, the grouping-rule k, the 3B model), and which numbers a human re-checked against the per-item files. As of the files I read, no result file records a human check; `analysis/check.py` verifies printed numbers against the registry mechanically, and that is not a human check. The disclosure must not claim one that did not happen.
4. **Responsibility.** All authors take responsibility for the correctness of methods, results and writing, as the CFP requires.
5. **Consequences for other checklist sections.** If the human labelling for the detector (H1) or extractors (H5) happens before submission, checklist section D (annotators, instructions, agreement) becomes Yes and needs its own text. The extractor and detector validation status is already stated in Sections 3 and 6.
6. **Anonymity.** The disclosure must not name the authors, the machines' owners (the project notes name two people for the two VMs) or the institution.
