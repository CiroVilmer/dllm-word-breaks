# Round 1: synthesis of the 24 section reviews

**Provenance.** Eight readers, one per review group and the same model as this file, read every review in full. Each returned an itemized extraction that kept the reviewers' file references, and this file merges the eight. "Verified" means checked against the file during extraction. Anything else is the reviewer's claim. No human has reviewed this synthesis. For Section 2, only requests that the current `sections/02-background.tex` still lacks are listed.

**Codes.**
- Reviewers:
  - Sections 1–7: `1a 1e 1n` = s1-intro arr / evidence / newcomer; `2a`…`7n` follow the same pattern.
  - Section 8: `8a` = s8-conclusion-arr, `8n` = s8-conclusion-newcomer, `8e` = s8-appendix-evidence.
- Reviewer item ids: W = weakness, Q = author-response question, # = evidence-table row, § = newcomer section.
- Severity: **B** BLOCKER, **M** MAJOR, m MINOR.
- `→Bk`: needs number Bk (Part B). RC: computed by a reviewer with a script outside the repo; must be re-derived.
- `l.` is a line of `reviews/material/<section>.txt` unless a file is named.

**Where figures and tables are handled.**

| Figure or table | Items |
|---|---|
| Fig. 1 | A.1 #17, #30 |
| Fig. 2 | A.4 #7, #19, #26 |
| Fig. 3 | A.5 #18, #26 |
| Fig. 4 | X5; A.7 #3, #28; A.10 #27 |
| Table 1 | A.2 #11, #21, #22 |
| Table 2 | A.3 #8, #14, #21 |
| Table 3 | A.4 #1, #17, #20, #27 |
| Table 4 | A.5 #4, #14, #19, #27 |
| Table 5 | A.6 #7, #11, #22 |
| Table 6 | A.7 #1, #21 |
| Table 7 (app-bench) | A.10 #16, #19 |
| Table 8 (app-langs) | A.10 #28 |

---

## A. Actions

### A.0 Recurring fixes

Apply each fix everywhere it is listed. Each one is counted again in every section where it occurs.

- **X1 B. Registration status.**
  - Replace every "registered test", "survives its test", "contrasts registered in advance", "We fixed the main contrasts and their analysis" and "passes a registered test on three benchmarks" with one account (Part C):
    - one pooled contrast was fixed in the checkpoint plan before the main runs;
    - the frozen preregistration had per-benchmark contrasts, Holm m = 5;
    - the contrast meets the planned Yes rule;
    - its label stays exploratory until the detector is validated.
  - Wording (4a W1.4): "The contrast meets the registered Yes rule. Because the detector has no human validation, our registration makes this label exploratory (Appendix A)."
  - Use one term throughout ("registered" or "preregistered").
  - Places: Abstract; S1 l.20; S3 l.78–79; S4 l.7 and l.20; Table 3 caption; S8; App A.
  - Who: 1a W2; 1e Req3; 3a W1 W2; 3e #46; 3n §1.6; 4a W1.4 W7; 4e #3 #10 #14 #17; 4n §1 §9; 5a W2; 5e #4 #39; 6e #5; 8a W1; 8e §3; 8n §2.
- **X2 B/M. Non-detection written as equality.**
  - Phrases: "same/unchanged accuracy", "matches its AR mode", "Accuracy does not move", "do not differ", "no more fragile", "costs Spanish nothing we can measure", "repairing word form does not repair accuracy".
  - Replace each with "no detectable difference", plus the interval and the smallest effect that interval excludes.
  - It is **B** where a registered verdict says otherwise: the fine-tune's `more_tpf_quality_loss_not_ruled_out`, and English `forgetting_not_ruled_out`, −2.0 [−6.0, +2.0].
  - Who: 1a W1 W6; 1e Req2 Req4; 1n S5; 4e #24; 5a W8 W9; 6a W2; 6e #22; 7a W2 W3; 7e T3 F7 A1; 7n §5 §8; 8a W2. →B23 B25
- **X3 B. "Removes".**
  - The facts:
    - PARD leaves a Spanish excess of +0.33 [+0.27, +0.40]; L2R leaves +0.16 [+0.09, +0.23].
    - PARD breaks 0.42 words per 100 against the AR model's 0.17.
    - The registered FLORES+ word-break test, PARD − L2R, is +0.47 [+0.38, +0.57], labelled "present" (`checkpoint-4/analysis/tables/word_breaks.csv`, verified).
  - Write "reduces to near the AR level" or "cuts from 2.53 to 0.42".
  - Places: Abstract; S1 item 2; S5 l.81 and the Table 4 caption; S6 l.5; S8.
  - Who: 1a 2c; 1e; 1n S4 S9; 5a W10; 5e #27 #38; 6e #1; 8a; 8e r6; 8n. →B13 B16
- **X4 B. "Joint training".**
  - NLD-3B's reference is its own weights decoded in AR mode.
  - Its source model, Ministral 3, was not run.
  - NLD-3B also continues an AR model: 1T AR + 300B joint tokens, against ≈1.31B for Fast-dLLM v2.
  - Write "with fixed weights, diffusion decoding leaves NLD-3B's gap unchanged".
  - Places: Abstract l.8; S6 heading and l.63; Table 5 caption; S8; Lim 8.
  - Who: 2a W5 Q4; 2e #6; 6a W2 Q7; 6e #21 #23 #31; 6n §4; 8a W4; 8e r10. →B18
- **X5 B. Swahili.**
  - The facts:
    - Under PARD, Swahili commits 2.52 [2.38, 2.67] tokens per pass, more than English's 2.43.
    - Its pass ratio, 0.42, equals English's.
    - 55.0% of PARD outputs and 61.5% of AR outputs hit the length cap.
  - Fix "saves fewer forward passes outside English" (Abstract, Intro item 3) → "in nine of the ten other languages (Swahili, where most outputs hit the length cap, saves as much as English)".
  - Fix the Fig. 4 caption "English commits the most".
  - Add Swahili to S7 with the cap caveat, and flag it in Table 8.
  - Who: 1a W3 Q4; 1e Req1; 7a W3 W4; 7e A7 C3; 7n §3.4 §6; 8n §5. →B34
- **X6 B. Machines.**
  - Three comparisons cross machines without saying so:
    - the grouping arms (cp2 VM) against their Top-k k = 2 reference (cp1 VM) (`checkpoint-2/RESULT.md` §Deviations 3);
    - the confidence cells of the square against its frontier cells;
    - the Qwen anchor (cp3) against the confidence rows (cp1).
  - S5 l.77 points to Section 3 for this, but Section 3 never mentions machines.
  - Fixes:
    - State the machines once in S3 and again at the start of S5.
    - Lead with the same-machine contrasts.
    - Extend App A deviation 5 and Lim 4.
    - Say that H2 reruns only the k = 2 co-reveal cell (`specs/paper_gaps/preregistration.md` §2).
  - Who: 1a W5; 3a W5; 3n §10.5; 5a W1 W6; 5e #2 #36; 8a; 8e L4; 8n. →B10
- **X7 B. Fine-tune data.**
  - "6.1 million (Spanish) tokens … the model wrote itself" is wrong:
    - 6.1 M counts tokens processed over 3 epochs, prompt plus answer.
    - The prompts are not model-written: GSM8K-es (6,587) and Bactrian-X (5,000).
  - "A quarter of the data, 1.5 million tokens" is the step-169 checkpoint of a single run (≈0.75 epoch).
  - Rewrites:
    - "7,206 Spanish prompts with the model's own greedy AR answers (≈2.0 M tokens, ≈1.5 M model-written), three epochs".
    - "after a quarter of the updates (1.5 M tokens processed)".
  - Places: Intro item 3; S7 l.62 and l.73; App G.
  - Who: 1a; 1e NoFile7; 7a W6 Q8; 7e F2 F11 P4 P10; 8e §9. →B26
- **X8 B. "Lies in the model" / "planner ruled out" / "decoder is not where the gap comes from".**
  - The cp4 preregistration commits to this wording (l.203, verified): "'The model part' is always written as 'what remains relative to L2R'".
  - Accuracy Q1 was registered as an estimate (l.86, l.96), and its interval [−0.87, +2.32] contains the 2-point threshold.
  - 6a W1 rewrite: "L2R commits one token per pass and still leaves a gap of +18.5 points, so most of the gap is not a cost of parallel commits. What frontier parallelism adds is small and uncertain: … interaction +1.5 [−2.0, +5.5], a share of 0.09 [−0.17, +0.36] of G(PARD)."
  - Say that "the planner" means PARD vs L2R only, and that "the model" includes block-diffusion inference.
  - Places: Abstract; Intro item 3; S6 l.6 and l.12–14; S8.
  - Who: 1a W1 Q3; 1e; 1n S10; 6a W1 Q1; 6e #3 #9 #11; 8a; 8e r10. →B17
- **X9 M. Order mechanism stated as fact.**
  - Phrases: "The cause is the word boundary and the order", "breaks that remain come from committing pieces out of order", "a matter of order", "The cause is local".
  - Replace with "Two interventions suggest two mechanisms (not registered) …", or measure the order (→B44).
  - S5 l.35 already calls it a hypothesis, so the S1 version is **B**.
  - This conflicts with a decision by Ciro (E3).
  - Who: 1a Q5; 1e; 1n §4.2; 5a W5; 5n §3; 8a W5; 8e r4; 8n.
- **X10 B. Number of resamples.**
  - S3 says every interval uses 10,000 resamples. The `c2.*` intervals (per-word and per-multi-token rates and ratios, 17.4×, 2.41) use 4,000 (`numbers_exp1.py:113`).
  - Rerun at 10,000, or state the exception.
  - Also say that single-cell intervals are unpaired.
  - Who: 3a W7; 3e #43; 4e #38; 5e #16; 8a §7.
- **X11 B. Two definitions of tokens per pass.**
  - S3 defines it as Σ/Σ, which is what Exp 1 uses.
  - NLD and the fine-tune use the mean of per-item ratios (`numbers_nemotron.py:23-25`, `numbers_ftes.py:17-19`); the ft-es protocol registered that mean (§4).
  - Define both, label each number with its definition, give pooled values where models are compared, and recheck the S7 correlation.
  - Who: 1e; 3e #40–42; 7e Q1 D1 F8. →B28
- **X12 B. "Upper bound".**
  - S4 l.82, and the note at `numbers_exp1.py:856`, contradict the detector: only checked multi-token words can count as breaks (`broken_words_v2.py` l.88, 109, 639–645).
  - Delete the clause, or write "the denominator includes skipped multi-token words, so the rate understates the break rate among checked words".
  - Who: 4a W2.4; 4e #41; 4n §6; 5e §5E. 5a disagrees (D1).
- **X13 B. Naming the extractor.**
  - S3 l.59 promises that each table names its MGSM extractor. Fig. 2(b) and Table 7 do not.
  - Add "answer extractors" to the abstract's validation sentence.
  - Describe the final-answer rule once.
  - Who: 3e #31; 1a; 1n §8; 8e §5.
- **X14 M. Credit prior work.**
  - Makarov et al.: the order × parallelism square; frontier decoding keeps the speed; the same two models.
  - Hou & Kwok (PARD): +4.4 over confidence-parallel decoding, −0.5 against pure L2R.
  - Xu & Cai: they already measured Fast-dLLM v2 in English, human-verified, 6.13 → 13.65% as the sub-block grows from 4 to 32.
  - CoDiLA and LSP.
  - DUS, which is close to NO-ADJACENT-PAIR.
  - Lee & Choi: they also propose a remedy, and their count is a proxy.
  - Fu et al. §3.3: the source of M2's loss.
  - Su et al.: retention of multilingual ability.
  - Fayyaz: credit at practice 1.
  - Who: 1a; 2a W1 W2 W5 W8 W10 W11; 2e §4; 5a W4 W7; 6a W4; 7a W7; 8a §3.1. →B42
- **X15 M. A fixed k is not the operating point.**
  - The k = 1 → Threshold contrast is +0.16 [−0.19, +0.50], inside the margin (8a RC; →B5).
  - Spanish MGSM accuracy at k = 4 is 12.0%.
  - Add this caveat in S1, S4 and S8, and move Lim 7 up.
  - Who: 1n §4.5; 4a W6; 8a W3 Q2; 8n.

### A.1 Abstract, Section 1, Figure 1

The abstract is exactly 200 words, so fixes must not add words. Full rewrites exist:
- 1a's agrees with the evidence checker.
- 1n's keeps phrases the others flag (D4).
- Both drop the fine-tune (E6).

1. **B. X1.**
   - S1 rewrite (1a): "We registered the main contrast and its margin before the main runs. We revised its metric after the pilot, and its decision label waits on the human validation the registration requires (Appendix A). The analyses of mechanism are exploratory."
   - Tag each finding as registered or exploratory.
2. **B. X5** (Abstract; Intro item 3).
3. **B. Abstract: "the evidence on their decoders comes from English".**
   - The paper's own citations contradict it: Fayyaz (25 languages), Rivera (7), Makarov (de→en).
   - Rewrite: "the evidence on what parallel decoding does to words comes from English".
   - Who: 1a W11; 1e NoFile4; 1n S1.
4. **B. l.8: "That independence is harmless when the tokens belong to different words".**
   - It contradicts Gu and Kang (both cited in S2), the paper's own splice category, and the k = 4 repetition rates (30.41 vs 23.18 per 100; 28.3% loops).
   - Rewrite (1a): "…matters most when the tokens are pieces of the same word …; Hersche et al. (2026) name multi-token words as such a case".
   - Who: 1a W4; 1e NoFile3; 1n S14.
5. **B. X9 + X3 in item 2.**
   - Current: "The cause is the word boundary and the order, and decoding at the frontier removes both".
   - Rewrite: "Pieces committed together break words; order explains the rest, as a hypothesis" (1a).
6. **B. X8.**
   - Phrases: "lies in the model"; "With the planner ruled out"; "What remains is in the model".
   - Replace with "is not explained by parallel commits".
7. **B. X7 + X2 in the item-3 fine-tune sentence.** Add:
   - English also rises, 2.40 → 3.13;
   - chrF++ −0.59 [−0.92, −0.27];
   - τ fixed at 0.9;
   - M1 at confidence scale 1.3 reaches 3.16;
   - the M2 vs M1 verdict.
   - Who: 1a W10 Q8; 1e; 1n S12. →B25 B26
8. **B. X2/X4 in the Abstract: "a jointly trained model matches its autoregressive mode in eleven languages".**
   - It counts Telugu, which S7 l.20 says "says nothing about decoding", and no equivalence margin was registered.
   - Rewrite: "loses no accuracy we can detect against its AR mode in any of the ten MGSM languages where it scores above floor (n = 200 each; the widest interval reaches −10 points)".
   - Who: 1a W1; 1e Req2; 7a W3; 7n §8. →B23
9. **M. X3: "removes the rest and keeps its parallelism".**
   - The clause merges two decoders. L2R commits one token per pass. PARD matches Threshold's tokens per pass only on Spanish MGSM (1.76 vs 1.71) and FLORES+.
   - Rewrite (1e): "A frontier decoder with the same parallelism as the threshold rule (PARD) cuts Spanish breaks from 2.53 to 0.42 per 100 words (AR source model: 0.17)".
   - Name and cite PARD, and add "(cross-machine; rerun pending)".
   - Who: 1a W5 W9; 1e; 1n S9.
10. **M. X6: "removes about half".**
    - Add "at k = 2, with Fast-dLLM v2" and "of one predicted word".
    - Lead with the same-machine contrasts: −4.73 against the placebo, −3.58 against random pace (1a's item-2 rewrite).
    - Who: 1a W5 Q2. →B10
11. **M. Placebo "removes none".** Write "removes no detectable share (−0.18 [−1.53, +1.18] of 8.83)". Who: 1e Req4; 1n S8.
12. **M. X2: "repairing word form does not restore task accuracy".**
    - The estimate is +4.5 [−2.5, +11.5].
    - Placed after the frontier clause, it hides PARD's +11.5 / +10.5.
    - Rewrite: "yet the Spanish–English accuracy gap on MGSM stays".
    - Who: 1a W6; 1e; 1n S4.
13. **M. Converted-model gap.**
    - Scope it to Fast-dLLM v2 and MGSM, and say the extractors are unvalidated.
    - Elsewhere it does not hold: IFEval +5.09 [−1.02, +11.00]; FLORES+ goes from +4.05 to −0.32 without preambles.
    - Cite Su et al.'s retention result.
    - Item 3: "+10.0 [+1.5, +18.5] (final-answer, exploratory) to +15.0 [+6.5, +23.5] (standard, registered)". Use one planner everywhere (D10).
    - Who: 1a W1 Q3; 1e; 1n S10; 6a W3 W5.
14. **M. "33.4% of words".** Write "With the Qwen2.5 tokenizer, 33.4% of the Spanish words of FLORES+…". With LLaDA's tokenizer it is 49.1 / 5.4. Who: 1a; 1e; 1n §1.
15. **M. "three benchmarks with three models".** Write "With Fast-dLLM v2 on three benchmarks…; two other dLLMs show the same sign (descriptive)", and name Fast-dLLM v2 at +7.75. Who: 1a W7; 1e; 1n S2.
16. **M. "tokens committed together are more often pieces of one word" is unmeasured.** Write "should more often be", or measure it (→B44). Who: 1a; 1e NoFile1.
17. **M. Fig. 1: say the example was selected.**
    - It comes from `analysis/fig1_example.py` `rank_key`, is exploratory, and its k = 4 output is broken throughout.
    - Caption: "an illustrative case selected …; not a rate".
    - Who: 1a; 1e; 1n §6.
18. **M. X13.** Write "Our word-break detector and answer extractors await human validation."
19. **M. "We release code and per-item results".**
    - items.csv and runs/ are gitignored (`.gitignore` l.68).
    - Keep the sentence only if they are released; anonymize (E13).
    - Who: 1e NoFile10; 1n §9.
20. **M. X14 in S1.**
    - Credit PARD, Makarov ("same two models"), Xu & Cai, CoDiLA/LSP, Lee & Choi, Su.
    - State the novelty as "Spanish and the planner manipulations".
    - Drop "without an AR control" as a criticism of Fayyaz, or say what our AR control adds.
    - Who: 1a; 2a W1 W8 Q2; 2e §4.1.
21. **M. l.5 citations.**
    - The LLaDA and Dream logs hold no cost claim: cite fu2026nemotron or wu2025fastdllm.
    - The v1 log has no speedup passage: cite v2 (2.6×).
    - Who: 1e NoFile9.
22. **M. Item 1: add the per-multi-token fragility.** 2.2 [1.7, 3.1]; L2R 0.6 [0.3, 1.1]. Name Fast-dLLM v2. The denominator is disputed (D3). Who: 1a W8; 1e.
23. **M. X15 after finding 1.** MGSM es 12.0; Threshold 2.53 vs 0.15; 1.27 vs 0.81 passes per word. Who: 1n §4.5.
24. **M. l.20 promises intervals.** Give them for −4.92, −0.18, 1.76, +10.0/+15.0 and 2.27 → 3.08, with the status and refutation criterion of each finding. Who: 1e; 1n §5.
25. m. l.4 → "Autoregressive (AR) language models write one token per forward pass, so the time to answer grows with the length of the answer." Who: 1a; 1e; 1n S13.
26. m. Add one wall-clock sentence: a pilot only, 1.00× (en) and 0.69× (es) at B = 16. Who: 1a; 1e.
27. m. Add the step mechanics (1n P2) and why separate planner from model (1n §4.3). Move "one can be repaired without the other" here. Use 1a's model sentence (W7), "Qwen2.5-7B-Instruct" throughout, and 1n's novelty sentence (S6).
28. m. Define frontier, planner, Top-k, commit, placebo and AR mode before first use; use one name for "word break". Point l.10 to Table 2. "Four tokens per step" is nominal (≈3.5 realized). Remove the slogans, triads and chiasmus. Who: 1n §2 §7; 2n §2; 4a.
29. m. Give the two rises before +7.75: "+8.2 in Spanish and +0.5 in English (difference +7.75 …, 1,625 pairs)". Who: 1e; 1n S3.
30. m. Fig. 1 fixes.
    - Caption: "commits 'sanc' and 'ada' to adjacent positions in the same pass, so 'ion' is never written".
    - The figure shows NLD-3B, but Fast-dLLM v2 is the tested model: say why, or redraw (E8).
    - "sancada" was found by a lexicon proxy: run the detector on it.
    - The bottom row is PARD at τ 1.0, which is L2R.
    - Write "any masked position of the block".
    - Wider crop, a grayscale-safe fill, a frontier arrow; float to page 1.
    - Who: 1a; 1e; 1n §6; 2n §7.

### A.2 Section 2 (only what the current `.tex` still lacks)

1. **B. L47–48 contradicts Limitation 6.**
   - Current: "We take up the first [tokenization] with a second language".
   - Rewrite: "We vary the language and the decoding order; tokenization stays confounded with the language (Limitation 6)."
   - Who: 2a W4; 2e #25. Severity differs between reviewers (D31).
2. **M. L52: "score best with an order close to left to right".**
   - li2026whyparallel is about decoding dynamics, not scores.
   - Ni et al. report pass@k on math and code, with a training remedy.
   - PARD §3 reports pure AR worst on LLaDA (D.2).
   - Rewrite: "…decode close to left to right (li; zhao) and lose accuracy as they move away from it (zhao); block diffusion models score best with a left-to-right sampler (hou; makarov); Ni et al. report higher pass@k …".
   - Who: 2a W7; 2e #26.
3. **M. L8 block caching cites wu2025fastdllm,** which describes an approximate cache for full-attention dLLMs. Cite arriola2025block (and v2), or say so. Who: 2a; 2e #4.
4. **M. L66: "the three most recent … English benchmarks only".**
   - d3LLM's evaluation is not in the log; Mix-FT reports no benchmarks.
   - Name the three, write "evaluate in English only", and check d3LLM or drop it.
   - Who: 2a; 2e #40; 2n §2.
5. **M. Place the grouping rules in their family:** CoDiLA, DUS spacing (≈ NO-ADJACENT-PAIR), Lee & Choi's remedy, LSP.
   - 2a's text: "…none measures word form across languages. Our ONE-PER-WORD and NO-ADJACENT-PAIR rules … are word-level and position-level members of this family".
   - Say what stays new: the placebo, the pace control, and form vs accuracy.
   - Who: 2a W8; 2e #23 #27.
6. **M. Report PARD's headline result:** +4.4 against confidence-parallel decoding; −0.5 against pure L2R. Who: 2a W10. →B42
7. **M. Training paragraph.**
   - Credit Fu et al. §3.3 for M2's loss (AR-mode teacher; `training/losses.py`).
   - Note that it is an on-policy distillation in the style of Su et al.
   - Cite whalen2026speculate.
   - Who: 2a W11; 7a W7.
8. **M. NLD's levers.**
   - Token counts: 1T AR + 300B joint vs 1.31B (≈230×).
   - The AR objective is kept.
   - Cite liu2026ministral3 at L10.
   - Who: 2a W5; 2e #6. →B42
9. **M. L63 still asserts parity:** "compared at the accuracy that AR decoding reaches" → "compare each language's diffusion decoder with the AR mode of the same weights". Who: 7a W5.
10. m. Give Xu & Cai's conditions ("1 to 92 of 359 ASSET outputs with Dream-7B"). Optional: the sub-block sweep. The LLaDA / Dream rates are not in the log. Who: 2a W3; 2e #22.
11. m. Table 1 caption: "the threshold rule of Fast-dLLM, which Fast-dLLM v2 uses at τ = 0.9 for its speed results". Who: 2a; 2e #15.
12. m. Name the window: an 8-token sub-block; a 32-token block for NLD. Who: 2a; 2e #11; 2n §1.
13. m. Expand L2R and PARD. State the prefix property. "PARD is L2R that may take several tokens when the model is sure". L2R is the S6 control (= hou's "pure AR"). Who: 2n §1 §9; 2e #12 #13.
14. m. Write "following Peng et al., without re-masking". Bib: the year of peng2026pathplanning (2025); the venue of kim2025trainworst. Who: 2a; 2e #7.
15. m. Define Makarov's effects (±1.9 / ±0.9) and "square". MGSM-en is a subset of GSM8K; cite cobbe2021gsm8k. Who: 2n §2 §5; 2e #31.
16. m. Fayyaz: write "also cost more"; name DiffusionGemma, FLORES and the 20 spaced languages; their unit is the reciprocal of ours. Optional: r = −0.81. Who: 2e #34; 2n §5.
17. m. Define the measure actually reported: the share of words with ≥ 2 tokens (Rust; Ács 2019). Who: 2a; 2n §4.4.
18. m. Failures paragraph: add a non-word example; give the second mechanism as a hypothesis; gloss "multimodality". Who: 2n §1 §4.
19. m. Small fixes: "We know of two studies"; DUS "keeps committed positions apart"; tian2026nextblock is about conversion only; the wording of the S6 pointer. Who: 2e #19 #20 #41 #44.
20. m. Uncited bib entries: zhong2026parallelism, zhang2026generationorder, sakurai2026unmaskingpolicy, kocabay2026diffutron, whalen2026speculate, cobbe2021gsm8k. Also the Makarov §7 family (unread) and NLD's self-speculation mode. Who: 2a W12.
21. m. Terminology: one verb for committing; "the likelihood of the sampler it will run"; one pair of axis names across S2, Table 1 and Table 4; gloss τ; "L2R (one)" → k = 1; state the English-only gap once. Who: 2n §1–§3 §6 §8.
22. m. Optional: an 8-position worked example in Table 1. Who: 2n §7.

### A.3 Section 3 (Setup, Table 2)

1. **B. X1 at l.78–79.**
   - 3e rewrite: "Before the main runs we registered per-benchmark contrasts of the rise in broken words from k = 1 to k = 4, Spanish minus English, with a margin of 1. The pooled contrast we report, its metric and the IFEval exclusion were fixed after registration but before the main runs (Appendix A)."
   - Name the documents with dates and commits; give an anonymized link; define "margin".
   - Give the order: register → pilot → metric change → runs.
   - Who: 3a W2 Q1; 3e #46; 3n §8.
2. **B. "We mark as exploratory every analysis that we did not register"** implies that registered means confirmatory. State that the main label is exploratory and that the intervals exclude detector error. Who: 3a W1; 3n §1.5.
3. **B. X11, Cost (l.72–73).**
   - Define passes per answer: mean nfe_total, prefill included.
   - Define passes per word: prefill excluded, letter words, FLORES+ first line.
   - Say passes are counted per sequence inside batches, and that neither measure is wall clock.
   - Delete "which is the cost a reader of that language pays".
   - Say why both measures exist: on IFEval Threshold, tokens per pass is 1.67 vs 1.57 but passes per word is 1.07 vs 0.91.
   - Who: 3e #40–42; 3a W6; 3n §8.
4. **B. X10 (l.76).** Also state the stratified pooled bootstrap, chrF++ recomputed per resample, and no multiplicity correction. Who: 3e #43.
5. **B. X13.** l.59 is false for Fig. 2b and Table 7.
6. **B. l.51: the pilot was "used to fix the metric and the analysis".**
   - This contradicts prereg §7: "Pilot outputs are not used to test any hypothesis".
   - Pooling was fixed on 2026-11-08, before the pilot.
   - Rewrite: "It set the token caps and the batch size, and after it we changed the word-break metric, a deviation from the registration (Appendix)."
   - Who: 3e #24.
7. **B. l.64: "absent from … a frequency list" is wrong.**
   - Listed words with Zipf < 1.5 are still flagged (`broken_words_v2.py:499-528`).
   - "either a non-word or a splice" adds no condition.
   - Rewrite (3a): "…no spelling dictionary of its language accepts it, its Zipf frequency is below 1.5, and it is not a known word of the other language. The rate does not separate splices of two words from other non-words."
   - Who: 3a W8; 3e #34 #35.
8. **B. Table 2 lists NLD's multi-token share as "not measured",** but the Nemotron prereg reports a fertility smoke of 20% vs 33% (l.86). Compute it (`scripts/fertility.py`) or explain. Who: 8e L8; 3a W9 calls it MAJOR (D27). →B41
9. **M. Complete the word-break paragraph.**
   - The tokens are the model's own; only multi-token words are checked.
   - Duplicates are counted apart, with precedence duplicate > splice > non-word.
   - Give the skip list. Skipped words stay in the denominator, which is all letter words, repeats included.
   - IFEval supplies ≈71–80% of the pooled words.
   - Define "cell".
   - The 28-pair exclusion applies to word breaks only: say why, and give its effect (IFEval τ 0.9 es goes from 4.04 to 2.87).
   - Who: 3a W3 W8; 3e #35–38; 3n §8. →B37
10. **M. Detector validity.**
    - Tipping-point precision: p > 0.18 / 0.38; redo it with the CI lower bound.
    - Recall blind spots: real-word errors; inflection.
    - Lexicon asymmetry: 22 regional es dictionaries against en_US + en_GB; state the wordfreq version.
    - Use the AR rate as anchor: 0.17 / 0.24.
    - Note that Xu & Cai's 8.08% is human-verified and ours is not.
    - Who: 3a W1 W4; 2a W3 Q3. →B37
11. **M. X6, plus a determinism paragraph.**
    - Two L4 VMs (driver 580.178.04).
    - Outputs depend on batch size (4/48 es and 14/48 en identical between B = 1 and B = 16) and on batch composition (83.5 vs 85.5).
    - bf16; the replicate was identical on 400/400; H2 is pending.
    - Who: 3a W5; 3e #17 #45; 8a §5.1. →B29 B48
12. **M. Protocol facts.**
    - Caps 512 / 128 / 1,280.
    - The registered FLORES+ first-newline cut, whose size differs by language.
    - lm-eval 0.4.13 prompts, 0-shot, chat template. Qwen received Fast-dLLM v2's prompt ids.
    - Pinned revisions; the sub-block KV cache; the chrF++ signature.
    - IFEval_es is not parallel: 64/541 lists and 18/31 language targets differ, and the counters differ.
    - Report the registered IFEval sensitivity without the language / length instructions, or justify its absence.
    - Who: 3a W4 Q8; 3e #19 #22 #27. →B36
13. **M. Truncation by language at k = 4,** with the registered DT5 sensitivity: MGSM 46.5 vs 13.0%; FLORES+ 29.8 vs 19.8; IFEval 79.4 vs 60.7. Who: 3a W4 Q6. →B8
14. **M. Add a design matrix** (model × planner × benchmark × n × batch × machine) or a "Decoders run" column. "200/962/491 pairs" is false for LLaDA, the arms, NLD and the fine-tune. Add one sentence on signs. Who: 3a W4; 3e #25; 3n §6.
15. **M. The registered "No" outcome was out of reach:** SE 0.653, so the 90% half-width (1.07) exceeds 1; the pilot already said "No reach". Who: 3a W7. →B38
16. **M. Extractors.**
    - Write: "change MGSM accuracy by up to 10.5 points (Qwen English 79.0 vs 89.5) and Qwen's gap from 3.5 to 8.5".
    - Give the smoke-run n and rates.
    - The standard extractor is lm-eval's flexible-extract.
    - Cite the harness (Zenodo), not biderman2026lessons (E14).
    - Who: 3e #28–30; 3n §3.7. →B35
17. **M. Confound in the AR control.** Qwen never saw the ≈1.3B conversion tokens. Fast-dLLM v2's own same-data AR baseline scores IFEval 69.5 vs 61.4 (`lit.fdv2.ifeval.*`). Who: 3e #4; 3n §1.1.
18. **M. LLaDA "has no block structure" is inaccurate.** Describe the run: one block equal to the cap; steps 512/128 and 128/32; EOS suppressed; a 25% subsample at batch 1; no IFEval; descriptive. Who: 3a W4; 3e #8 #16.
19. **M. Equal k is not equal dose across models:** 8 vs 32 vs the whole canvas; batch 16 vs 32. Who: 3a W9.
20. **M. State that speed is measured in forward passes, and the S6 registration timing** (it holds only for L2R and PARD-FLORES+). Who: 8a §5.1 §5.3; 3e #47.
21. m. Table 2: the MGSM token ratio per tokenizer (n = 250); NLD "from AR; joint AR + diffusion"; repeat 33.4 / 5.9; a caption reading (5.7×, 9.1×). Who: 3a; 3e #10 #11; 3n §6.
22. m. Models paragraph: "three dLLMs and one AR model"; name the main model and say why; "masked-token loss only"; "evaluates only English benchmarks …"; NLD 1T / 300B / 45B. Who: 3e #1–5.
23. m. Benchmark and decoding wording: `[[design.tau]]` and `[[design.qwen.batch]]`; AR passes counted on replay; sub-block; L2R = threshold-prefix at τ 1.0; why only es/en. Who: 3e #12–23; 3n §2 §3.
24. m. PARD sub-block scope: the code calls it a hypothesis (`count.py:276-277`); PARD §5 and Makarov §3 support it. Who: 2e §2.
25. m. Prose: "does not belong to one model", "keep the standard one", "drawn and unlabelled"; the comma at l.78. Who: 3n §3 §7.

### A.4 Section 4 (RQ1, Figure 2, Table 3)

1. **B. X1.**
   - l.7 → "The contrast we fixed before the main runs".
   - l.20: "survives its test".
   - Table 3 caption → "In the checkpoint plan only the first row is a test; the original preregistration tested each FDv2 and LLaDA row (Appendix A)".
   - l.56 LLaDA "(descriptive, no test planned)" is false: LLaDA was in the m = 5 family.
   - Who: 4a W7 Q1; 4e #3 #10 #14 #17; 4n §9; 8e §3.4.
2. **B. l.65 "These two contrasts were not preregistered" is false,** and "MGSM only / alone" (l.61, l.66) leaves out FLORES+.
   - They were registered as Q3a.1 (prereg L115–120, verified).
   - FLORES+ chrF++: 45.59 → 30.79 (es) vs 52.84 → 44.53 (en); difference −6.49 [−7.71, −5.29], beyond δ = 2.
   - Heading: "Task scores fall further in Spanish on MGSM and FLORES+, not detectably on IFEval".
   - If chrF++ cannot be compared across target languages, say so.
   - Who: 3a W2 Q2; 4a W8 Q6; 4e #25–27; 4n §5G. →B1 B2
3. **B. X12 (l.82).**
4. **B. l.79 uses k = 1 shares with k = 4 rates.** "29.0% vs 4.0%" are k = 1 output shares (7.25 × 2.24 ≠ 17.4). Use 23.1 / 3.0, or say "k = 1 outputs". Who: 4a W2.2; 4e #37; 4n §6. →B7
5. **B. S4 contradicts S5 l.75.** Qualify S4 with "at k = 4" and S5 with "at the parallelism of Threshold". Who: 4n §5H.
6. **B. X10 (l.80–81).**
7. **B. Fig. 2 caption claims 95% intervals.** The k = 2 points have none (`figures.py:63`), and the bars are per cell, not paired. Who: 4e.
8. **M. State the registered decision rule at l.8.**
   - No: 90% CI inside ±1. Yes: 95% CI > 0. Reverse. Otherwise Inconclusive.
   - Say that No was out of reach.
   - l.19 → "The whole interval lies above +1, and so does the interval of each benchmark".
   - Say why the margin is 1.
   - Who: 4a W1.3 Q2 Q8; 4e #5 #8. →B38
9. **M. The test checks a prediction, not the mechanism.**
   - 4a's l.5: "We first ask whether, at the same number of tokens per step, more Spanish than English words come out malformed; Section 5 asks why".
   - Report the relative scale: ×4.48 vs ×4.28; ratio of ratios 1.05 [0.64, 1.69]. Say why the additive scale was registered.
   - 17.8% / 21.7% of k = 4 breaks have no co-revealed pieces.
   - Who: 4a W1 Q3 Q5; 4e #1; 4n §5C. →B4 B12
10. **M. Why words break at k = 1, and why the rise is tested.** 4n: "Even at k = 1 … Comparing rises removes both, as long as neither changes with k". Who: 4n §5A.
11. **M. Detector bias across languages, inside S4.**
    - Give the AR floor at l.18.
    - Recall is asymmetric: English errors often form real words or duplicates.
    - Spanish false alarms: enclitics, names.
    - Retitle (E5).
    - Who: 4a W5 Q9. →B37
12. **M. Exposure and fragility (l.77–83).**
    - The fragility gap already exists at k = 1: 2.3 [1.6, 3.4] (`c2.pooled.k1.ratio.permulti`).
    - The per-multi rate grows ×5.6 / ×5.7.
    - Per *checked* word at k = 4: 52.1 vs 36.8, ratio 1.42. 88% of es vs 56% of en multi-token words are checked.
    - 17.4 needs its interval [13.0, 24.6].
    - Define fragility.
    - Competence confound: compare at matched `min_conf`.
    - Retitle the paragraph.
    - Who: 4a W2 Q4; 4e #36 #39; 4n §6. →B6 B4
13. **M. l.83 "disappears"** → "is not detected (ratio 0.6 [0.3, 1.1] for L2R, against 2.3 at k = 1)". Who: 4e #42; 4n §6.
14. **M. l.72 "It pays in passes instead" is wrong for MGSM accuracy.**
    - es −9.5 vs en −3.5, difference −6.0 [−13.5, +1.5] (`sq.parconf.*`).
    - l.74: the widening holds on MGSM and FLORES+, not on IFEval (1.23 → 1.17), and only barely pooled (1.23 → 1.28). The pooled k = 4 ratio is 1.46.
    - l.75 is a hypothesis, MGSM only.
    - l.71 needs an interval.
    - Who: 4a W3; 4e #30–35; 4n §4 §8. →B47
15. **M. X15.** →B5
16. **M. l.64 "the two drops do not differ"** → "we detect no difference (+2.4 [−3.9, +8.8]); the interval does not rule out 5 points either way". Under the registered rule this is Inconclusive (CI90 [−2.85, +7.74]). Who: 4e #24. →B38
17. **M. l.55–59: other models.**
    - Drop "a first sign that the model matters", or list the confounds: window (8 / 32 / canvas), batch, tokenizer.
    - Credit Xu & Cai's model difference (D.2).
    - The NLD FLORES+ row is mostly preambles and short outputs: drop it or add a caveat.
    - LLaDA: 50/240 pairs at batch 1.
    - Give 7.24 its interval.
    - Who: 3a W9; 4a W4 Q7; 4e #16 #21; 2a W3. →B41 B46
18. **M. Robustness of the k = 4 probe.**
    - At k = 4: loops 28.3 / 16.7%; truncation 45.8 / 30.0%.
    - Sensitivities: loop-free +10.43; untruncated +7.47; non-repeated words ≈ +12.2; k = 2 +6.01.
    - Move k = 2 into the main text: 6.30 of the 8.21 Spanish rise has happened by k = 2 (E8).
    - Who: 4a W6; 4e; 4n §5B. →B8 B9
19. **M. k = 8 is a registered secondary that was run and not reported.** −0.53 [−1.00, −0.03], label "no"; Spanish 1.91 with ≈80% loops. Add it to Fig. 2, or say why not (E7). Who: 3a W2 Q3; 4e. →B3
20. **M. Table 3.** Add window and realized tokens-per-pass columns; say sizes are not comparable across models; drop the NLD FLORES+ row or caveat it. Who: 4a W4; 4n.
21. m. Define "dose" as the same k. Doses are equal in tokens per pass (3.53 vs 3.52), not in words. Who: 4a; 4n §2; 4e #2.
22. m. Give the DiD formula. Define "pooled": a ratio of sums, in which IFEval is 73–80% of es words. Who: 4n; 4e #6.
23. m. l.63 has the sign wrong: "Spanish loses 49.5 points and English 35.0; the difference is −14.5 [−25.0, −3.5]". Name the extractor. Who: 4a W8; 4e #22 #23.
24. m. l.70 → "commits every position whose confidence exceeds 0.9, and at least one per step" (`count.py:235-259`). Who: 4e #29.
25. m. Remove the slogans at l.20, l.69, l.72, l.75. Give the l.57 intervals once. Reconcile 1,625 = 200 + 962 + 463 with 491. Who: 4n §8; 4a.
26. m. Fig. 2: x is measured per panel; explain why x < k; "stay near zero" hides a 4.4× English rise; mark (b) exploratory and name its extractor; add a legend, k labels and readings. Who: 4a; 4e; 4n.
27. m. Table 3: 200 + 962 + 463 pairs; the 28 excluded pairs; LLaDA's seeded quarter; headers; a reading. Who: 4a; 4n.

### A.5 Section 5 (RQ2, Figure 3, Table 4)

1. **B. X1: the grouping contrasts were registered.**
   - Q3b.1–2 at k = 4 (prereg l.153–174); moved to k = 2 on 2026-11-12 (`320e46c`).
   - Add "All analyses in this section are exploratory (Appendix A)", and "(set after the registration)" after l.11.
   - Who: 1e; 3a W2 Q4; 5a W2; 5e #4 #39; 5n §2.
2. **B. X6.**
   - The arms and their reference ran on different machines, undisclosed, and l.77 points to the wrong section.
   - 5a: "the placebo and every English arm contrast lie within 0.2 breaks per 100 words of the reference, which bounds a machine offset on this rate if the placebo has no effect; H2 measures identity directly."
3. **B. l.71 "in Spanish alone" is wrong:** the English interval [−0.12, −0.01] excludes 0.
   - Rewrite: "far more in Spanish, −2.19 [−2.52, −1.89], than in English, −0.06 [−0.12, −0.01] (MGSM and IFEval pooled)".
   - Who: 5e #30; 5n §7. →B14
4. **B. X3 in the Table 4 caption and l.81.** Write "shrinks the Spanish excess from about +2.3 to +0.2–0.3 per 100 words". →B13
5. **B. l.75 "on word form we can" is contradicted by Table 4,** where parallelism adds only +0.17 / +0.21.
   - 5a rewrite: "Under a fixed k Spanish loses more word form to parallelism (Section 4). Under the adaptive rules of this square, parallelism adds little and the Spanish excess comes with confidence order." (D5)
   - Who: 5a W6; 5e #34. →B14
6. **B. The l.26 heading and l.28 contradict Table 4,** where the frontier repairs both.
   - Current l.28: "We report this as a result: … removing the first leaves the second".
   - 5a rewrite: "Halving Spanish word breaks changes accuracy by +4.5 points on MGSM [−2.5, +11.5] and −0.4 on IFEval [−4.5, +3.5]. We detect no gain, and across rules the drop in breaks does not track accuracy. We read word form and task accuracy as separate outcomes of the planner, a reading that 200 MGSM items cannot settle."
   - Add the baselines: 46.0 / 67.0 at k = 2 (D6).
   - Who: 5a W8; 5e #13; 5n §4.
7. **B. The pace control is described wrongly.**
   - `RandomPaced.select` (`grouping.py` l.165–222) drops a position only where one-per-word falls short, so it removes the same-word co-commit.
   - 5a: "matches one-per-word's count at every step by dropping a random member of the plain top-k pair … does not choose a replacement from another word".
   - Drop "so it tests whether a slower pace alone helps", and report tokens per pass per arm.
   - Disputed (D2). Who: 5a W3 Q3. →B40
8. **B. X10:** 2.41 [2.05, 2.83] and the per-multi ratios.
9. **M. Lead with the same-machine contrasts.**
   - one-per-word − placebo −4.73 [−5.98, −3.55];
   - − random-paced −3.58 [−4.56, −2.60] (registered, unused);
   - − no-adjacent-pair −1.42 [−2.34, −0.53].
   - Make the l.11 criterion explicit.
   - Who: 5a W1 Q1; 5e #1 #10. →B10
10. **M. Report the registered k = 4 arms (and k = 8).**
    - es one-per-word − random-paced −4.42 [−5.71, −3.18].
    - one-per-word − plain −7.17 (cross-VM).
    - MGSM +4.5 [−1.5, +10.5].
    - One sentence in the text plus an appendix row.
    - Who: 1e; 3a Q4; 5a W2 Q2; 5e. →B11 B3
11. **M. Interpret no-adjacent-pair.**
    - It removes 3.50 of the 4.92 (71%); word identity adds −1.42.
    - Credit DUS.
    - Retitle: "Committing neighbours together causes most breaks; the word boundary adds to it".
    - l.5 → "should lower them more than a rule blind to word identity".
    - Who: 2a W8; 5a W4. →B10
12. **M. l.7 → "…of the same *predicted* word".**
    - Add the manipulation check: 0.3% vs 42.6% co-committed; placebo 33.2%.
    - R3's 86.7% was measured on pilot cells.
    - About 1 Spanish candidate in 7–8 is assigned to the wrong word.
    - Who: 3a; 5a; 5e §2; 8e §7. →B12 B37
13. **M. X9: the floor paragraph (l.30–35).**
    - Retitle: "…consistent with order".
    - Cite `mechanism.csv`: 87 of 7,072 one-per-word breaks are co-committed.
    - The excess 3.91 − 2.41 ≈ 1.5 is unexplained (the scopes differ, D7).
    - L2R on the same items is 0.20 [0.12, 0.28]; add a paired k = 1 − L2R contrast.
    - Add the reveal-order analysis, or drop "when the model has not yet fixed which word it is writing".
    - Say what would refute it.
    - Who: 5a W5 Q4; 5e #15–18; 5n §3. →B12 B13 B44
14. **M. The square.**
    - The order effects and PARD − Threshold are fully confounded with machine; say so in the first sentence.
    - The English confidence cells are anomalous: 76.5 / 73.0 vs 83.6 / 82.5 in the PARD paper (cp4 l.301: "not explained").
    - Report L2R − k1 (`sq.orderone`: es +3.0 [−4.0, +10.0], en +6.5 [+1.5, +11.5]).
    - Report the interaction, which cancels the machine offset: es −8.5 [−16.0, −1.0].
    - "raises MGSM accuracy in both languages" is false for the one-token Spanish pair.
    - n = 200 cannot resolve 2 points.
    - Who: 5a W6 Q5; 5e #26–32; 5n §7. →B15
15. **M. l.76 "replicates Makarov …, the same signs … on another benchmark".**
    - Our English parallelism effect, −1.50 [−3.50, +0.26], has no sign.
    - Our order effect is +8.5 against their +5.3.
    - MGSM-en is a subset of GSM8K.
    - At their default window, Threshold is 84.8 and PARD 86.7, against our +10.5.
    - 5a rewrite: "The English half agrees in sign with Makarov et al. (2026), who cross the same two choices for this model on the full GSM8K test set with a 128-token window (+5.3 and −1.9 points). Our order effect is larger and our parallelism effect is not distinguishable from zero."
    - Do not call it a replication before H2.
    - Who: 2a W2 Q1; 5a W7; 5e #35. →B42
16. **M. X2: "no more fragile" and l.40 "only because".**
    - Retitle: "…per-word excess is no longer detectable".
    - The rates sit at the AR false-alarm level.
    - Write "point estimates above two" (the lower bounds are 1.6–1.7).
    - Recompute per checked word.
    - Who: 3a Q5; 5a W9; 5e #20–22; 5n §4. →B6
17. **M. l.79–81: "PARD keeps the parallelism … the faster one, so nothing in the decoder is left to trade".**
    - Spanish commits 1.76 tokens per pass vs English 2.25, ≈28% more passes per token.
    - Speed is not measured; in the pilot Threshold ran at 0.69× AR in Spanish.
    - Only τ 0.9 was run.
    - On IFEval PARD commits fewer tokens per pass than Threshold (1.47 < 1.67).
    - Write "within the interval of L2R (−1.0 [−5.0, +2.5])".
    - Use 5a's rewrite and 5n's bridge to S6.
    - Who: 5a W10 Q7; 5e #37 #38; 5n §8.
18. **M. Fig. 3 caption (a):** "one-per-word more than halves Spanish breaks (56%), no-adjacent-pair lowers them by 40%, the placebo leaves them unchanged; arms and plain Top-k ran on different machines". Who: 5a W4; 5e #5; 5n §6.
19. **M. Table 4:** add intervals and a machine column (5n's 2×2 table*, or six paired contrasts), plus a passes-per-word column. Who: 5a W6; 5n §7; 8a §3.2.
20. **M. X14 in the headings:** credit Makarov. Who: 2a W1.
21. m. English: "every pooled interval contains zero". Per multi-token word English does respond (19.4 → 13.8). Who: 5a; 5e #11.
22. m. Give the scope of each sentence: MGSM+IFEval n = 663 vs three benchmarks 1,625. 8.83 here vs 8.66 in Fig. 2. Give n per arm. Who: 5e; 5n §3.
23. m. Placebo = "predicted word starts shifted one token to the right", with one description shared with App E. Define "grouping rule". Who: 5e §2; 5n §1.
24. m. Say why only k = 2, MGSM and IFEval. Who: 5a Q6.
25. m. Formatting: no double negative ("lowers by −4.92"); put intervals next to their numbers; the off-grid +0.26. Who: 5a; 5n §5.
26. m. Fig. 3: annotate 8.83; add a k = 1 − k = 2 line (≈ −6.4); role labels; tokens per pass per arm. The text cites Fig. 3b for IFEval, but the panel shows MGSM. Who: 5a; 5e #6 #12; 5n §6.
27. m. Table 4: sign directions; "computed before rounding"; mark the exploratory rows; Qwen = the false-alarm level; the accuracy gap stays (+15.0 / +18.5 / +20.0). Who: 5e #24; 5n §7.
28. m. Define square, effects, floor, pace, fragile and faster. Thin the paragraph that carries 13 estimates. Remove the slogans (5n §9). Optional: one-per-word does not shift breaks into repetition (1.61 vs 1.48).

### A.6 Section 6 (RQ3, Table 5)

1. **B. l.66 describes the FLORES+ scorer backwards.**
   - Rewrite: "our scorer keeps only the first line (Section 3), so for these outputs it scores the preamble and drops the translation".
   - Evidence: `checkpoint-4/analysis/flores_preamble.py` l.2–7 (verified).
   - Who: 6e #33.
2. **B. X8** at l.6 and l.12–14; the "model part" wording (cp4 l.66, l.203).
3. **B. l.13 gives the wrong reason** ("200 MGSM items alone could not rule out …").
   - Rewrite: "In accuracy the pooled interval contains both 0 and the 2-point threshold, the outcome the registration anticipated (MGSM alone has 8–10% power at 2 points)."
   - Who: 6e #9; 6n §7.2.
4. **B. X1 at l.11.**
   - Rewrite: "We registered it as a test on FLORES+ (threshold 1 chrF++) and as an estimate on MGSM and IFEval, read against 2 accuracy points".
   - Define the threshold against δ (5 pp).
   - Who: 6e #5; 6n §6.
5. **B. X3 at l.5.**
   - Rewrite: "brings Spanish word breaks close to English (0.42 vs 0.09 per 100 words, Table 4; unvalidated metric)".
   - Do not call it a "gap" for word form.
6. **B. l.49 contradicts Limitation 2.**
   - Current: "Qwen already has a gap of +8.5 [+3.0, +14.0]".
   - Limitation 2 says to read only what both extractors support; with the standard extractor the gap is +3.5 [−2.0, +9.5]. Give both.
   - Who: 6e #17. →B18
7. **B. X4: the heading, l.63 ("joint training protects a second language") and the Table 5 caption.**
   - Retitle: "With fixed weights, diffusion decoding leaves NLD-3B's gap unchanged".
   - Compare like with like: FD L2R → PARD +1.5 [−2.0, +5.5] vs NLD AR → PARD −0.5 [−6.0, +5.5]. Add the paired difference of widenings.
   - Table 5 caption (6n): the references differ, the analysis is exploratory, the extractor is unvalidated, n = 200, units, "we detect no widening".
   - Who: 6a W2 Q7; 6e #21 #23 #31; 6n §4 §5. →B18
8. **M. Report the registered FLORES+ tests:** Q2 +0.23 [+0.10, +0.36] ("present", below δ) and the word-break tests (+0.47, +0.45). Who: 3a W2; 6e #10; 8a W2. →B16
9. **M. Report the registered share (Reading 4):** MGSM 0.09 [−0.17, +0.36]; FLORES+ 0.05 [+0.02, +0.10]; pool 0.10. Who: 6a W1 Q1; 6e #11. →B17
10. **M. Report the registered IFEval decomposition:** G(L2R) +5.09 [−1.02, +11.00]. The widening is established on MGSM only; scope the abstract. Who: 6a W5 Q5; 8a W2. →B20
11. **M. Rewrite l.48–52.**
    - +15.0 has no interval.
    - The text switches silently from PARD to L2R.
    - +10.0 and +15.0 are one quantity under two extractors; only Qwen moves (+3.5 → +8.5).
    - The robust finding is the Spanish loss: L2R −11.0 / −14.0; PARD −12.0 / −16.0.
    - Add the decoder × extractor 2×2 with a standard-extractor column: the registered +16.5 is in no table.
    - Say why L2R heads the result and why Table 5 switches extractor.
    - 6e rewrite: "For L2R the widening is +15.0 [+6.5, +23.5] with the standard extractor and +10.0 [+1.5, +18.5] with ours (PARD: +16.5 and +13.0). Fast-dLLM v2's own gap does not move with the extractor; Qwen's does."
    - Who: 6a W3 Q4; 6e #17 #19; 6n §3 §5. →B18
12. **M. l.47 "This decomposition was registered"** → "registered as a reported estimate, not a test". G(PARD) was observed before the cp4 registration; its §1 quotes it. Who: 6e #15; 6a W3 Q2.
13. **M. X2 at l.56** → "We detect no widening; widenings above 5.5 points are excluded (final-answer extractor)". Who: 6e #22.
14. **M. The hypotheses paragraph.**
    - Vu's scope: mT5, summarization, wrong-language output. Add the observable check: fidelity 97.0 vs 97.5%.
    - Su: "argue", plus their retention result.
    - The Fast-dLLM v2 NTP baseline as a pattern: IFEval 61.4 vs 69.5, MATH, average, the 1.5B reversal. GSM8K and MATH are not in the log.
    - "names no language and evaluates only English benchmarks".
    - The conversion sample (1,600 clustered records, langdetect, descriptive): "In 1,600 records sampled from the eight files … langdetect labelled no prompt or response as Spanish".
    - The registered mask-context confound (cp4 l.66).
    - Refutation conditions.
    - Who: 6a W4 Q8 Q9; 6e #26–30; 6n §4. →B22 B45
15. **M. Language fidelity is a registered descriptive outcome (cp4 l.72) and is missing.** Who: 6a Q6; 6e #28. →B22
16. **M. FLORES+ paragraph (l.65–68).**
    - Lead with the all-pairs rescoring on the translation line: G(L2R) −0.65 [−1.35, +0.03]; G(PARD) −0.41 [−1.12, +0.28].
    - Keep the no-preamble subset as a sensitivity, with intervals; define the 244 dropped pairs.
    - The registered tests survive the rescoring.
    - "part of" understates.
    - The preamble rate depends on the decoder (7.8% at k = 1), so drop "for converted models".
    - Mark it exploratory, or move it to App C (E8).
    - Who: 6a W5 Q10; 6e #32–36; 6n §8.5. →B21 B36
17. **M. Truncation vs Qwen.** 5.0 / 6.0% vs 1.5% of Spanish answers are cut. Give the widening on untruncated pairs. Who: 6a W6. →B8
18. **M. l.13 "The translation cost is real":** read it with the dose (registered Reading 3). PARD commits 1.18 tokens per pass on FLORES+ vs 1.76 on MGSM. Who: 6e #8.
19. **M. Headline planner.** The Intro uses L2R (+10 to +15) and S6 uses PARD (+16.5); pick one (D10). Who: 6a W3; 6n §11.
20. **M. Explain the `dose.csv` same-output share:** 30% es vs 86% en. Who: 1a Q6. →B40
21. **M. X6.** The Qwen anchor (cp3) and the confidence rows (cp1) ran on different machines. State that the S6 Qwen, L2R and PARD cells share one VM and the 400/400 replicate. Who: 3a W5; 6e #4.
22. m. One name per quantity (gap = en − es; G(X)). Name the extractor in the Question paragraph (63.5 / 83.5 vs 65.0 / 86.5). Make the Table 5 intervals legible. Who: 6a; 6e #2; 6n §2 §5.
23. m. Decomposition sentence with the registered definition (16.5 = 20.0 − 3.5); 6n's closing accounting sentence. Who: 6e #13; 6n §8.4.
24. m. The Qwen reference depends on the batch. FLORES+ Q1 has two intervals in two files; cite one. Who: 6a.
25. m. Define the pooled weighting (71% IFEval), the conversion dataset, the language identifier (D19) and "family". Use "Qwen2.5-7B-Instruct". Who: 6n §2 §6; 6e #12.
26. m. Title: "RQ3: Where Does the Remaining Accuracy Gap Come From?". Rewrite the slogans: "sit in the model", "protects", "its sign does not", "Part of what looks like". Who: 6n §7 §10.

### A.7 Section 7 (RQ4, Figure 4, Table 6)

1. **B. X2 in the l.68 heading, l.70 "Accuracy does not move", and the Table 6 caption.**
   - Heading (7n): "Tokens per pass rise; an accuracy loss of up to 5–6 points is not ruled out".
   - Add: "Our registered comparison, M2 against M1, gives +0.34 tokens per pass [+0.28, +0.40] at 0.0 accuracy points [−5.5, +5.0]; by our registered rule (a loss of at most 5 points) a quality loss is not ruled out. In English, M2 − M0 is −2.0 [−6.0, +2.0], and our rule does not rule out forgetting."
   - Add an M2 − M1 row to Table 6.
   - Who: 7a W2 Q4; 7e T3 F7 F9; 7n §5 §8. →B25
2. **B. X7 (l.62, l.73).**
3. **B. X5.**
   - Fig. 4 caption (7a): "Among languages with usable outputs, English commits the most and Bengali the fewest; Swahili's high value comes from outputs cut at the length cap".
   - l.21 and l.24: AR truncation 61.5%; AR accuracy 10.5%; tokens per pass 3.04 on truncated outputs vs 1.88 on the rest.
   - Treat Swahili like Telugu, or report its untruncated value.
   - Add Swahili and Thai to l.24.
   - →B34
4. **B. X11.** Footnote the pooled values: NLD 2.25 / 2.33 vs 2.29 / 2.43; fine-tune 2.22 → 2.90, +0.68 [+0.60, +0.75] vs +0.81. →B28
5. **M. "Remedy" (title l.1, heading l.60) is unsupported.**
   - Reasons: no M0 at lower τ; M1 at scale 1.3 reaches 3.16; the held-out loss rose; the prompts are in-domain; English rises as much; word breaks do not change.
   - Title options: "RQ4: Eleven Languages with the Same Weights" (7a) or "RQ4: Does the Saving Hold Beyond English, and Can Training Raise It?" (7n).
   - Heading: "A fine-tune for the decoder" (E6).
   - Who: 7a W1 W8; 7n §9 §11; 1a W10.
6. **M. "What this does not show".**
   - It does not show adapters beating a lower τ for M0. The gap-run prereg's ≈3.03 at τ 0.7 is a hypothesis; do not print it.
   - It was not run in Bengali, and English rises as much.
   - The held-out loss rose, 1.0942 → 1.0996 / 1.1062, with `diverged=True` (`ft-es/training/logs/s2s3-chain.txt`).
   - Who: 7a W1 Q5 Q6; 7e P12; 7n §4.5. →B32
7. **M. l.71–72.** FLORES+ tokens per pass rise only 1.52 → 1.67 (+0.15 [+0.14, +0.17], a fifth of the MGSM gain). 6,587 of the 11,587 prompts translate GSM8K-train. Who: 7a Q7; 7e F10.
8. **M. l.80, −0.59 chrF++.**
   - It is scored on an extracted span (unvalidated `scoring/flores_extract.py`), not with the first-line cut. With the first-line cut, M2 − M0 is +2.61 [+1.38, +3.90], and 787/962 outputs open with a label line.
   - M1 − M0 is −0.82, so "price of the gain" is unsupported.
   - The cap is 256 tokens (D12).
   - Who: 7e W4 Q9; 7a; 7n §5. →B30
9. **M. l.74 "helps only once merged".**
   - Fused but unmerged it reaches 0.96 at B = 32.
   - The timed merged model is not the evaluated one: 123/200 outputs identical; accuracy 85.5 vs 84.0.
   - Memory 15.9 vs 10.0 GiB; two timing runs; no interval.
   - Cite a fine-tune batch key, not `nld.design.batch`.
   - Who: 7a W9 Q10; 7e T2 F12. →B33
10. **M. X14 at l.64.**
    - Credit Fu et al. §3.3 (read it into the log first).
    - Write "states shaped like PARD's".
    - M2 differs from M1 in two things, the masking and a soft-label teacher, so M2 vs M1 cannot isolate the PARD alignment.
    - Who: 7a W7 Q9; 7e F4 P8; 7n §2.
11. **M. X2 at the l.15 heading and l.18.**
    - Add: "The intervals exclude a loss larger than 6 points in every language but Bengali (10 points). Averaged over the ten languages, PARD − AR is +0.5 [−1.2, +2.2] (exploratory)".
    - The extractor is unvalidated, also on native scripts.
    - Who: 7a W3 Q1; 7e A1 A5; 7n §3.1. →B23
12. **M. l.26 "at the accuracy of AR in both"** → "with no detectable accuracy difference in either (Bengali −3.0 [−10.0, +4.0])". Bengali PARD answers are longer (323 vs 303). Who: 7e S4 S5. →B34
13. **M. l.20, Telugu: give the reason.** 109/200 AR and 120/200 PARD outputs have no extractable answer, and outputs are ≈50 tokens; the extractor was built for es/en. Who: 7a W10; 7e A5 A6; 7n §3.3. →B34
14. **M. Correlations (l.28–31).**
    - The 8-language subset was chosen by its value: `numbers_nemotron.py` L73–74 calls it "the only 8-language subset … whose Pearson r rounds to −0.40". State a rule and call it post hoc, or drop it.
    - Fisher CIs: [−0.90, −0.09], [−0.84, +0.26], [−0.86, +0.43].
    - Write "The sign is negative in every subset, but once Telugu is out the intervals include zero", and mark it exploratory inline (E15).
    - Who: 7a W5 Q2; 7e R1 R3 R4; 7n §3.7. →B24
15. **M. l.31, Fayyaz.**
    - Rewrite: "Fayyaz et al. report r = +0.65 between tokens per word and passes per token over 20 space-delimited languages with another model (translation, no AR or quality control). Our variables and languages differ, and our estimate is too imprecise to say whether the relation is weaker."
    - Explain the sign flip.
    - "No control for accuracy" applies across our languages too.
    - Who: 2a W9; 7a W5; 7e R7; 7n §3.8.
16. **M. Competence confound.**
    - r(AR accuracy, tokens per pass) is +0.96 over 9 languages and +0.85 over 8.
    - Token cost is measured on questions, not answers (AR answers: es 241 vs en 298 tokens).
    - Add the within-language checks: length ratio 0.97–1.07; 55 items both decoders answer correctly.
    - Heading: "differs by language".
    - Who: 7a W4 Q3; 7e S1. →B24
17. **M. Question paragraph:** give the hypothesis, what would refute it, and the registration status (the NLD differences were registered without a rule; the correlations are exploratory). 7n §10 has a rewrite. Who: 7n §4.2; 7e R8.
18. **M. M0 (83.5%, 2.27) vs the NLD-PARD Spanish cell (85.5%, 2.29):** separate runs that differ in batch composition (`ft-es/checkpoint-1/RESULT.md` "M0 reproducibility check"). Add a footnote. Who: 1e; 3a Q7; 7e T4; 7n §4.6. →B29
19. **M. Add:** "Fewer passes are not the same as less time: a diffusion pass processes a whole block, and Appendix D shows the time advantage shrinks with batch size." Who: 3n §1.4; 7n §4.7.
20. **M. If S8 keeps "recovers part of it",** give the es–en gap before and after (fpw ratio 1.270 → 1.165, −0.105 [−0.141, −0.069]), exploratory and conditional on H3. Who: 7a W8; 8n. →B31
21. **M. Table 6.**
    - Intervals on M2 − M0.
    - n = 200, τ 0.9, B = 32.
    - Passes and Time are Spanish only.
    - Explain "1" and "–": M1 is untimed although the protocol lists it.
    - The caption should define M0–M2.
    - Who: 7n §7; 8n §7.
22. m. Word form is unchanged: +0.01 [−0.09, +0.10]. Pick one registry definition. Who: 7n §9. →B27
23. m. Define the AR mode vs L2R, token cost, the direction of the ratio, the 512 cap, the "standard masked-diffusion loss", "merged" and τ. Introduce M0 first. Who: 7n §1 §2.
24. m. Add "we compare the ratio of PARD passes to AR passes, which divides the length out"; shorten the l.24 list. Who: 7n §3.5.
25. m. Multiplicity: ≈43% chance of a false hit over 11 tests. Japanese AR truncation is 9.0 vs 6.0%, and 5 of the 19 PARD-only correct items are capped AR outputs. en/es come from Nemotron checkpoint 1, the others from checkpoint 2. Who: 7a; 7e A4.
26. m. l.66: the AR identity holds by construction. l.78 → "Sharpening M1's softmax (logits × 1.3, which leaves its predictions unchanged)". Who: 7a; 7e F6 W2.
27. m. Why tuning should raise tokens per pass (hypothesis); passes 109 → 85 (−22%); the dParallel / d3LLM scale (D.2); d3LLM's AUP at l.79; why PARD and not self-speculation. Who: 7a W7; 7n §4.4; 2a W12 Q7.
28. m. Fig. 4: paired vs marginal intervals; the extractor; order by cost; a direction cue; define the x-axis; title "Tokens per pass"; a Spanish marker that survives grayscale; readings (7n caption). Who: 7e C2; 7n §6.
29. m. Prose: "We report the tendency and do not claim a law", "in the spirit of training for the sampler one runs", the slogan headings. Who: 7n §11.

### A.8 Section 8 (Conclusion)

1. **B. X1: "passes a registered test on three benchmarks".**
   - Rewrite: "With Fast-dLLM v2, the rise in word breaks from one to four tokens per step is 7.75 per 100 words larger in Spanish than in English [+6.50, +9.04], pooled over three benchmarks and positive in each; this is the contrast we registered, and its decision label stays exploratory until the detector is validated (App. A)."
   - Who: 8a W1 Q1; 8e r2; 8n.
2. **B. X3: "removes both mechanisms".**
   - The registered FLORES+ word-break test is "present"; PARD 0.42 vs L2R 0.21.
   - 8n rewrite: "…Spanish breaks fall from 2.53 to 0.42 per 100 words". Its per-multi-word clause needs X2 wording.
   - →B16
3. **B. X8: "The remaining gap sits in the model".** Rewrite (8a): "…its weights or its block-diffusion attention, which this model does not let us separate".
4. **B. X4: "joint training did not".** Rewrite: "in a jointly trained model, diffusion decoding keeps the gap of the AR mode of the same weights".
5. **B. "the saving in forward passes shrinks in languages that cost more tokens" contradicts S7** ("do not claim a law").
   - Rewrite: "varies by language and is smallest in Bengali; with one model and one task we cannot tell token cost from how well the model knows the language".
   - Who: 7a W4; 8a W7; 8e r11.
6. **M. Delete "The cause is local" (X9).** Write "Two interventions suggest two mechanisms (not registered): committing pieces of one word in the same step, and committing them out of order." Who: 8a W5; 8n.
7. **M. "five times as many words exposed" has no key.** Use 5.7× (references) or 7.3× (k = 1 outputs) (D9), and define "exposed". Who: 8a W9; 8e r5. →B7
8. **M. "so the decoder is not where the remaining gap comes from" does not follow.**
   - Rewrite: "L2R, which commits one token per pass, has the same Spanish accuracy as PARD (+0.72 [−0.87, +2.32]), so parallel commits do not explain the remaining accuracy gap".
   - Use X2 wording, and add FLORES+ Q2 (D11).
   - Who: 8e r7; 8n.
9. **M. Scope the conversion claim.** "…widened its MGSM gap by 10 to 15 points, depending on the extractor; on IFEval the widening is not distinguishable from zero, and on FLORES+ it is a preamble habit" (D10). Who: 8a; 8e r9.
10. **M. "although a small fine-tune recovers part of it".**
    - Drop it, or write "a small Spanish fine-tune raises tokens per pass in Spanish and English; by its own rule a quality loss is not ruled out".
    - If kept, it needs B31 (E6).
    - Who: 7a W1; 8a W2 Q4; 8e r12; 8n Q5.
11. **M. X15:** split the headline into fixed k vs confidence order. →B5
12. **M. Add "as our automatic detector counts them".** Name Fast-dLLM v2 in the first claim; LLaDA and NLD show the same sign (descriptive). Who: 8a; 8e r1; 8n.
13. **M. Practice 1, "before calling it faster".** Wall clock exists only as a pilot (1.00× / 0.69×). Write "cheaper in forward passes", or report wall clock; credit Fayyaz. Who: 8a §3.1.
14. **M. Practice 2.** Its rationale is a hypothesis in S4, and our own tables never report passes per word (add them to Table 4). Write "per word, or per character for unspaced scripts". Who: 8a §3.2.
15. **M. Practice 3, "one can be repaired without the other"** → "a rule that halves word breaks need not change accuracy". Recommend a validated word-form check. Who: 8a §3.3; 8e r15.
16. m. Add a decoder recommendation ("try a frontier planner first") and magnitudes. Full rewrites: 8a §2, 8n §2.

### A.9 Limitations

1. **B. Item 10.** Word form was measured only in es and en, and the word definition does not apply to zh, ja or th. Who: 8a; 8n.
2. **M. Item 1.**
   - Replace "which a detector artefact would not explain" with "A detector error that is constant across planners cancels in our contrasts; one that grows as outputs degrade would not".
   - The label stays exploratory until the bars are met; this covers all word-form numbers.
   - Give: AR 0.17 / 0.24; Zipf +8.12; placebo −0.18; Qwen per-multi 0.48 vs 3.91.
   - The sheets cannot estimate recall: 50 unflagged vs 400–800 planned (`spec.md:665`).
   - Who: 8a; 8e L1; 8n. →B37
3. **M. Item 2.** Up to 10.5 points. "Under both" holds only for FD vs Qwen; NLD and S7 use the final-answer extractor only. Give the rule and the range of the widening. Who: 8a; 8e L2. →B35
4. **M. Item 3.** The measured scale (85.5 vs 83.5); deterministic on one machine (400/400); batch size changes 44/48 Spanish outputs. Who: 3a; 8a W6. →B29
5. **M. Item 4: X6.** Covers the arms and the Qwen anchor; the order effects may include a machine difference.
6. **M. Item 5.** Give widths, not "a few points": paired accuracy ±4–7; gap differences ±6–9; +4.5 [−2.5, +11.5] allows +10. Who: 8a; 8n.
7. **M. Item 7 (X15).** "+7.75 overstates what a deployed decoder does". Move it to second place. Who: 8a; 8n.
8. **M. Item 8.**
   - The references are asymmetric, so NLD tests the decoding mode, not joint training.
   - Name the other differences: tokenizer (20 vs 33%), window, batch, extractor.
   - Write "differ in several ways at once".
   - Who: 8a W4; 8e L8.
9. **M. Item 9.** The registered check outcomes; "one evaluation task (MGSM)"; M2's loss differs; the held-out loss rose; H3 is pending; no Bengali; in-domain prompts. Who: 7a W1; 8a; 8e L9.
10. **M. Missing limitations.**
    - Passes are not time.
    - The S6 registration came after PARD was observed.
    - Some registered outcomes are unfavourable.
    - One τ and one block configuration.
    - Boundary prediction is 86.7% accurate.
    - Run-to-run variation.
    - A pointer to the deviations.
    - Each fact must first appear in the main text.
    - Who: 8a §5.3; 8e §2.
11. m. Item 6: the eleven-language analysis has no word-form outcome; LLaDA shows the same sign. Who: 8a; 8n.

### A.10 Appendix (content of App A: Part C)

**App A**

1. **B. Rewrite "What we registered".**
   - 8e: "We preregistered (2026-11-02) a family of word-form contrasts: the k = 1 → 4 rise per benchmark (Holm, m = 5, LLaDA included) and three grouping-rule contrasts at k = 4. Before the main runs we reduced the decision to one contrast pooled over the three benchmarks, margin 1 (deviations)."
   - Add definitions of registered, test and estimate (8n).
   - Who: 3a W2; 4a W7; 8e §3.1.
2. **B. "We did not register: the score contrast … the grouping-rule contrasts" is false** (Q3a.1, Q3b) and contradicts deviation 4. Who: 1e NoFile8; 4e #25; 5a W2; 8e §3.3.
3. **B. "For the fine-tune we registered …".**
   - The protocol is "draft, not frozen".
   - Rewrite: "the analysis plan … was written before its evaluation (the file is marked draft; no human predictions)".
   - Report the verdicts.
   - Who: 1e; 3a W2; 7a W2; 8e r6. →B25
4. **M. "Before the frontier runs"** → "Before the L2R runs (PARD's MGSM and IFEval cells had already run and motivated the design)". Who: 3e #47; 6a Q2; 8e r2.
5. **M. Report all four registered FLORES+ tests** (scores and word breaks), with δ (5 pp, 1 chrF++, 0.25) and the effect-first rule. Call the decomposition "reported, not tested". Who: 8a W2 Q3; 8e r3–4. →B16
6. **M. NLD:** the L2R gate and P1–P5 were registered but are not scored. Who: 8e r5. →B24
7. **M. Correct deviations 1–6 and add the missing ones (C.2).**
8. **M. Make App A a per-contrast table.**
   - Mark exploratory items where they appear.
   - State "everything not listed as registered is exploratory".
   - Complete the exploratory list: Threshold passes per word, the preamble rescoring, the conversion-data check, the LLaDA / NLD rows, wall clock, the fine-tune curve, confidence scaling, word-rule agreement, batch identity.
   - Who: 3a W10; 3e #48; 8e §3.3; 8n.
9. m. List wording: "es/en ratios per multi-token word"; why NLD's rise is k = 2 → 4; "Pearson (P5 proposed Spearman)"; "(Sections 4 and 7)". Who: 8e; 8n.

**App B**

10. **M. The skip list is incomplete:** other-script words, special tokens, the last word of capped outputs (`words.py:51`). Who: 8e §4.
11. **M. Splice definition (`broken_words_v2.py:596-614`).**
    - The suffix ends a known word in the same output.
    - The prefix starts a known word (or has Zipf ≥ 3.0).
    - No single word explains both.
    - "sancada" is a non-word because "sancionada" explains both ends; add a real splice.
    - Who: 3a W8; 8e; 8n.
12. **M. Duplicates:** the adjacency rule, the allowlists and the precedence. Who: 8e; 8n.
13. **M. Loops.**
    - The loop rule is "a convention, not calibrated" (`table37.py:13`); loops stay in the denominator (28.3 vs 16.7%).
    - Add the loop-free contrast, the non-repeated variant and k = 8.
    - Note that IFEval dominates.
    - The per-item-mean sensitivity is not implemented.
    - Who: 3a W3; 8e; 8n Q1. →B3 B9
14. **M. Validation status.**
    - 100 flagged + 50 unflagged per language; second sheets 50 + 50; drawn 2026-11-11 (`annotation-det2/README.md`).
    - The sheets cannot estimate recall.
    - The AR rate bounds false alarms only "if the AR outputs hold no real breaks".
    - Who: 8e; 8n. →B37 B39
15. m. Name the dictionaries (`hunspell.py:46-50`) and explain Zipf (1.5 ≈ 30 per billion). τ was not tuned. Move +6.01 (k = 2) to S4. Who: 8e; 8n.

**App C**

16. **B. X13:** Table 7 names no extractor. Also add the note about the other machine. Who: 3e #31; 8e §5.
17. **M. "we checked it by reading a sample"** → "checked on a few items only and is not validated" (`flores_preamble.py:6-9,23`). Give an example. Who: 6a W5; 6e #32; 8e; 8n.
18. **M. LLaDA:** the 25% subset at batch 1 is a deviation. Call it a "LLaDA check" and define the schedule (512 → 128, 128 → 32). Who: 8e §5; 8n.
19. m. Table 7: n, batch, intervals, es − en, a reading; the column gap on p. 15; FLORES+ with the translation line. Who: 6e #36; 8n.

**App D**

20. **B. "it shrinks sooner in Spanish" is wrong in proportional terms** (÷2.23 vs ÷2.19). Write "Spanish starts with a smaller advantage, so it reaches parity at batch 8 rather than 16" (D8). Who: 8e §6. →B48
21. **M. Identity counts for the main cells:** k1 16/100; k4 8/100; Qwen 24/48 and 19/48; cache off 8/48 and 16/48. Who: 8e §6. →B48
22. **M. "hold the batch size fixed"** → "batch size, not batch composition". Who: 8e §6. →B29
23. m. Say which direction the ratio runs (> 1 = diffusion faster); give the score and break-rate change from B1 to B16. Who: 8n Q2.

**App E**

24. **B. The SHIFTED-BOUNDARY one-liner contradicts deviation 4.** Keep one description, and say whether the placebo commits as many tokens per step as one-per-word. Who: 8n §4E Q3. →B40
25. **M. R3's agreement comes from pilot co-reveal cells, not from the arms.** The conflict set changes in 26.5% of es steps vs 5.3% of en steps: "one Spanish candidate in eight is assigned to the wrong word". Who: 5a; 8e §7. →B37
26. m. Define candidates and pairs and the leading-space convention; add "a step may commit fewer than k tokens". Who: 8e; 8n.

**App F**

27. **B. X5 in the Fig. 4 caption;** change "see text" to App F. Who: 8n §5.
28. m. Table 8: "PARD / AR"; n = 200; daggers on sw and te; a reading; cost on 250 questions. Drop "word definition…". Explain why Spanish needs 241 AR passes vs English 298 although its cost is 1.16× (questions vs answers). Who: 7n; 8e §8; 8n.

**App G**

29. **B. X7: "6.1 million tokens in all"** → "about 2.0 million tokens (prompt and answer), seen three times (6.1 million processed)". →B26
30. **B. The M2 loss description leaves out its core.**
    - It is NVIDIA's self-speculation loss: LK KL/TV against the AR-mode logits, T = 3, top-200, η = 0.5, plus CE; frontier uniform in 1..31; branch probability ρ = 0.5 (`losses.py:7-37`, verified).
    - Cite Fu, and define "frontier" here.
    - Who: 7e P8; 8e §9; 8n.
31. **B. X7: "Data size" shows checkpoints of one run.** Rename it "Training progress: after 25, 50, 75 and 100% of the updates". Who: 7a W6; 7e P10; 8e.
32. **M. Both runs are flagged `diverged=True`** (held-out 1.094 → 1.100 / 1.106; native 1.437 → 1.297). Who: 7e P12; 8e §9. →B32
33. **M. Wall-clock conditions.**
    - MGSM-es, τ 0.9; B = 32 is 200 items in 7 batches; B = 1 is 50 items.
    - "Merged" = a precomputed bf16 W + sBA (`nemotron_lora.py:421`); 77/200 outputs differ.
    - Say "two timing runs".
    - Who: 7e P11; 8e §9. →B33
34. m. Hyperparameters: lr 5e-5, warmup 21, AdamW wd 0, clip 1.0, micro-batch 4, max length 1024, seed 0, "rank 32, α = 64". Sources and filter reasons: cap 2,191, not Spanish 1,266, wrong 527; 7,603 → 7,206 + 397. Hours 4.13 / 4.16 from the logs. Who: 7e P1–P9; 8e. →B39

**App H**

35. **M. Missing compute:** ft-es checkpoint 2 took 1.74 L4-h (`ft-es/checkpoint-2/COST.md:13`), and the timing and smoke runs are not counted. Who: 8a §7; 8e §10. →B43
36. m. Give the total (77.3 L4-h without cp2), define GPU hours, versions (D.4), caps. Who: 8a; 8e; 8n.

### A.11 Whole paper

1. **M. Page limit:** the end of S7, Fig. 4 and the Conclusion fall on page 9 (`page-09.png`). Cut ≈0.6 page (E9). Who: 8a W8.
2. **M. No AI-assistant disclosure.** Checklist E1 must be Yes: an agent launched GPU jobs and wrote RESULT / COST files. Say which numbers a human re-checked. Checklist D applies if H1 / H5 labelling happens (E13). Who: 8a §7 Q9.
3. m. Optional Ethics section: licences (MGSM, FLORES+ CC-BY-SA-4.0; IFEval Apache-2.0; IFEval_es CC-BY-4.0) and the FLORES+ gate for released files. Who: 8a §6.

---

## B. New numbers to register

**Modules:** exp1 = `numbers_exp1.py`; nem = `numbers_nemotron.py`; ftes = `numbers_ftes.py`; lit = `numbers_literature.py`; design = `numbers_design.py`; extra = `numbers_extra.py` (owns `cost.*`, `r3.*`); derived = `numbers_derived.py` (arithmetic only).

"Exists" means confirmed in `generated/registry.json` (2,478 entries). Paths are under `results/` unless they start with `analysis/` or `specs/`. A CSV cell is written as `file [row selector] column`.

| # | Proposed key | Definition | Source | Value reported (who; RC?) | Sections | Module |
|---|---|---|---|---|---|---|
| B1 | `c1.flores.{es,en,diff}` (+`.ci`, `.pairs`) | FLORES+ chrF++ change k = 1→4, per language and es − en | Points: existing `score.flores.k{1,4}.*`. CI: corpus chrF++ from per-item `chrf_stats` in `cp1-main-flores/items.csv`, paired bootstrap over 962 pairs, 10,000 resamples; extend `register_c1` | −14.80 / −8.31; diff −6.49 [−7.71, −5.29] (4e RC, 2,000 resamples) | S4, App A | exp1 |
| B2 | `rel.{mgsm,flores,ifeval}.k4.{es,en}` | k = 4 score relative to k = 1 | `comparison-final/checkpoint-1/plots/data/score_relative.csv [benchmark, setting=k4-b16, lang] relative, rel_ci95_low/high` | FLORES+ 0.675 [0.660, 0.691] vs 0.843 [0.829, 0.857] (file) | S4 | exp1 |
| B3 | `t37k8.pooled.{est,ci,label}` (+ per benchmark); `wb.pooled.k8.*`; `loop.pooled.{k2,k8}.*`; `rep.pooled.{k2,k8}.*`; `arm8.{opw,rp}.wb.pooled.es` | k = 8 contrast, rates, loops, duplicates; k = 8 arms | `checkpoint-1/tables/ksweep-k8/table37.csv [scope=pooled] estimate, ci95_low, ci95_high, label`; `ksweep-k{2,8}/table37_descriptive.csv` (`word_break_per_100`, `loop_sample_rate`, duplicates); arms: `cp3-dllm-*` items.csv | −0.53 [−1.00, −0.03] "no"; 1.91 / 0.22; loops 80.3 / 77.5% (k8), 1.7 / 0.6% (k2) (file); arms −0.64 [−1.25, −0.00], +0.82 (5e RC) | S4, Fig 2, S5, App B | exp1 |
| B4 | `rel.pooled.k4k1.{es,en,ratio}` (+ per benchmark); `c2.pooled.growth.permulti.{es,en}` | k4/k1 ratio of break rates; ratio of ratios; growth of the per-multi-token rate | Points: derived from `wb.*.k{1,4}` and `c2.pooled.k{1,4}.*.permulti`. CIs: `cp1-main-*` items.csv, stratified bootstrap | es 4.48 [3.73, 5.36], en 4.28 [2.65, 7.09], ratio 1.05 [0.64, 1.69] (4a RC, 4,000); per benchmark MGSM 10.8 / 14.4, FLORES+ 5.1 / 5.5, IFEval 4.0 / 3.7; growth 5.6 / 5.7 | S4 | exp1 + derived |
| B5 | `t37thr.pooled.{est,ci,pairs}` (+ per benchmark) | Rise k = 1 → Threshold τ 0.9, es − en | `cp1-main-*` items.csv, k1-b16 vs tau0.9-b16, table37 pipeline, IFEval exclusion, stratified paired bootstrap, 10,000 resamples | +0.16 [−0.19, +0.50] (8a RC, 2,000; its pipeline reproduced +7.75) | S1, S4, S8, Lim 7 | exp1 |
| B6 | `c2.pooled.{k1,k2,k4,thr,l2r,pard}.{es,en}.perchecked`, `.ratio.perchecked` (+ci); `c2.checked.share.k4.*` | Breaks per 100 *checked* multi-token words | Points: Σ `word_breaks` / Σ `n_multi_words` over the bins of `checkpoint-1/plots/data/mechanism.csv`. CIs and L2R/PARD: word rows in `<run>/metrics/broken_words@2/*.jsonl` | k4 52.1 / 36.8 (1.42); k2 33.4 / 19.4 (1.72); k1 9.3 / 7.0 (1.33); thr 9.9 / 7.5 (1.32); checked 46,026 / 52,325 es vs 4,480 / 8,065 en (4a RC) | S1, S4, S5 | exp1 |
| B7 | `c2.share.k4.{es,en}` (rename existing `c2.share.*` → `.k1`) | Multi-token share of k = 4 outputs | items.csv Σ `bw_multi` / Σ `bw_words`, k4-b16 | 23.1 / 3.0 (4a, 4e RC). For "five times", existing `fert.qwen.ratio.multi` = 5.7 | S4, S8 | exp1 |
| B8 | `trunc.{mgsm,flores,ifeval,pooled}.k4.{es,en}`; `t37notrunc.pooled.{est,ci,pairs}`; `c1.mgsm.diff.notrunc`; `gap.fdl2r.extra.notrunc`; `len.mgsm.{l2r,pard,qwen}.{es,en}.trunc` | Truncation at the token cap by language; DT5 sensitivity | `truncated` column of `cp1-main-*` items.csv (cp3/cp4 for S6); `checkpoint-4/analysis/tables/lengths.csv share_truncated` | MGSM 93 vs 26 of 200; FLORES+ 287 vs 190 of 962; IFEval 390 vs 298 of 491; pooled 45.8 / 30.0% (3a, 4a RC); untruncated +7.47 [+6.89, +8.08], 670 pairs (4a RC); S6: L2R 5.0, PARD 6.0, Qwen 1.5% (file) | S3, S4, S6 | exp1 |
| B9 | `t37.sens.noloop.{est,ci,pairs}`; `t37nr.pooled.k{2,4,8}.*`; `wb.norep.pooled.{k1,k4}.*`; `t37pim.pooled.*` | Repetition-free sensitivities | items.csv; loop = `bw_duplicate` / `bw_words` ≥ 0.15; denominator of non-repeated words; points from `table37_descriptive.csv` | loop-free +10.43 [+8.52, +12.52], 998 pairs (4a RC); non-repeated +6.52 / +12.15 / +9.01 (3a RC); es 2.39 → 15.19, en 0.14 → 0.79 (4e arithmetic); item mean ≈ +8.2 | S4, App B | exp1 |
| B10 | `armsb.opw.wb.pooled.{es,en}.{est,lo,hi,ci,a,b}` (+ mgsm, ifeval); `armnap.opw.wb.pooled.{es,en}.*`; derived `arm.opw.share`, `arm.nap.share.opw`, `armrp.opw.share` | Same-machine grouping contrasts (existing but unused: `armrp.opw.wb.pooled.es.*`) | sb: `checkpoint-2/plots/data/contrasts.csv [a=k2-gopw-b16, b=k2-gsb-b16, outcome=word_breaks_per_100, tau=1.5, scope=pooled, lang] estimate, ci95_low, ci95_high`. nap: compute from `cp2-arms-{mgsm,ifeval}/items.csv`, stratified, 10,000 resamples | sb es −4.73 [−5.98, −3.55], en −0.28 [−0.56, +0.02] (file); rp −3.58 [−4.56, −2.60] (exists); nap −1.42 [−2.34, −0.53] (5a RC); shares 55.7%, 71%, 41% | Abstract, S1, S5, App A | exp1, derived |
| B11 | `arm4.{opw,rp}.wb.mi.{es,en}`; `arm4rp.opw.wb.mi.{es,en}`; `arm4.opw.score.mgsm.es` (+ci) | Registered k = 4 arms (plain k4 reference from cp1, another VM) | `checkpoint-3/plots/data/cells.csv`; descriptive in `checkpoint-3/RESULT.md` l.1 (10.51 / 3.52 / 7.98, no exclusion); contrasts: `cp3-dllm-*` + `cp1-main-*` items.csv | rp − opw es −4.42 [−5.71, −3.18], en −0.39 [−0.68, −0.13]; opw − plain −7.17 [−8.65, −5.75]; rp − plain −2.75; MGSM +4.5 [−1.5, +10.5] (5a, 5e RC) | S1, S5, App A | exp1 |
| B12 | `mech.k4.nocorev.{rate,share}.{es,en}`; `mech.k2.{plain,opw,rp,nap,sb}.{es,en}.cocommit.{n,share}`; `mech.k2.{plain,opw}.es.breaks.{co,notco}` | Breaks in words with no co-committed pieces; manipulation check | `checkpoint-1/plots/data/mechanism.csv` and `checkpoint-2/plots/data/mechanism.csv [setting, lang, bin] word_breaks, n_multi_words, wb_per_100_multi` | k4 bin 1: 4,255 / 23,958 es (17.8%), 358 / 1,647 en (21.7%); bin-1 rate 9.3 → 31.1 es, 7.0 → 21.4 en; opw 6,985 of 7,072 not co-committed (98.8%); plain 9,482 co / 6,722 not; co-committed words: plain 42.6%, opw 0.3%, placebo 33.2% (file) | S4, S5 | exp1 |
| B13 | `wb.pooled.{l2r,pard}.gap.{lo,hi,ci}`; `wb.pooled.{l2r,pard}.vsqwen.{es,en}.{est,ci}`; `c2.mi.l2r.es.perword`; `c2.mi.k1l2r.es.diff` | Frontier es − en excess with CI; frontier minus AR per language; L2R on MGSM + IFEval; k1 − L2R | Paired bootstrap over cp1 / cp3 / cp4 items.csv (IFEval exclusion) | L2R +0.16 [+0.09, +0.23], PARD +0.33 [+0.27, +0.40] (5e RC); vs Qwen: points only (0.21 / 0.42 vs 0.17), **nobody computed an interval**; L2R MI 0.20 [0.12, 0.28] (5e RC) | S1, S5, S6, S8, Table 4 | exp1 |
| B14 | `sq.wb.{parconf,parfront,par}.{es,en,diff}` (+ci); `pvt.wb.pooled3.es` | Word-break version of the square's parallelism effect; PARD − Threshold over three benchmarks | items.csv of the four cells, C2 method | thr − k1 es +0.17 [−0.18, +0.50]; PARD − L2R es +0.20 [+0.13, +0.27], en +0.03; average es − en +0.17 [−0.01, +0.34]; −2.11 [−2.40, −1.84] (5e RC, 4,000) | S5 | exp1 |
| B15 | `sq.inter.{es,en,diff}` (+ci) | Order × parallelism interaction = `sq.parconf` − `sq.parfront` (= `sq.ordermany` − `sq.orderone`) | C3 method; the point estimate follows from existing `sq.*` | es −8.5 [−16.0, −1.0], en −4.0 [−8.0, 0.0] (5a RC) | S5, Table 4 | exp1 |
| B16 | `q1wb.flores.{est,ci,label}`, `q2wb.flores.{est,ci,label}`; `q{1,2}.flores.label` | Registered FLORES+ tests (word breaks and scores); existing: `q1.flores.*`, `q2.flores.*` | `checkpoint-4/analysis/tables/word_breaks.csv [scope=flores, question=Q1/Q2]`; `scores.csv` category | wb Q1 +0.47 [+0.38, +0.57], Q2 +0.45 [+0.36, +0.55], "present", no-first "yes" (verified); score Q2 +0.23 [+0.10, +0.36] (exists) | S5, S6, S8, App A | exp1 |
| B17 | `decomp.{mgsm,flores,ifeval,mi}.share` (+lo, hi, ci) | Registered share of the gap, I / G(PARD) | `checkpoint-4/analysis/tables/decomposition.csv share, share_ci95_low, share_ci95_high` | MGSM 0.09 [−0.17, +0.36]; FLORES+ 0.05 [+0.02, +0.10]; MI 0.10 [−0.13, +0.38]; IFEval 0.11 [−0.74, +1.00] (file) | S1, S6 | exp1 |
| B18 | `gap.{qwen,fdl2r,fdpard}.std.gap` (+ci); `gap.fdpard.i` (+ci); `gap.fdq1.mgsm`; `gap.{fdl2r,fdpard}.{des,den}.{std,final}` (+ci); `gap.fdvsnld.{l2r,pard}` (+ci) | Gap per extractor and decoder; Qwen's gap under the standard extractor; final-extractor interaction; per-language change vs Qwen; FD widening minus NLD change | Points: `score.mgsm.{qwen,l2r,pard}.*`. CIs: `paperlib.paired_bootstrap` (10,000, seed 0) on `cp3-ar-mgsm`, `cp4-dllm-mgsm` (L2R), `cp3-dllm-mgsm` (PARD) and `nemo-a-mgsm` items.csv, standard and `mgsm_final_correct` columns. Existing: `gap.*.gap`, `gap.fdl2r.extra`, `decomp.mgsm.gl2r` / `gpard` | Qwen std +3.5 [−2.0, +9.5] (6e RC; `analysis/style/gaps.csv` gives [−2.50, +9.01], D21); L2R 18.5 [11.5, 25.5]; PARD 20.0 [13.0, 27.0]; interaction +3.0 [−1.0, +7.0]; final Q1 +2.0 [−1.5, +6.0]; L2R es −11.0 / −14.0, en +4.0 / −4.0; PARD es −12.0 / −16.0, en +4.5 / −3.0 (arithmetic); FD − NLD +13.5 [+3.0, +24.0] (PARD), +11.5 [+1.5, +21.5] (L2R) (6e RC) | S1, S6, S8, Table 5 | nem |
| B20 | (exist) `decomp.ifeval.{gl2r,gpard,i}`, `decomp.mi.gl2r` | IFEval and pooled decomposition | registry | +5.09 [−1.02, +11.00]; +5.70; +0.61; +7.96 | S6, S8, Abstract | exp1 |
| B21 | `flores.gap.{l2r,pard}.tline.{est,ci}`; `q{1,2}.flores.tline.*` | All-pairs FLORES+ rescoring on the translation line | `analysis/flores/rescored_contrasts.csv [cut=translation_line, contrast=…] estimate, ci95_low, ci95_high` | −0.65 [−1.35, +0.03]; −0.41 [−1.12, +0.28]; Q1 +0.40 [+0.25, +0.54]; Q2 +0.24 [+0.07, +0.41] (file) | S6, App C | exp1 |
| B22 | `fid.mgsm.{l2r,pard,qwen}.{es,en}` (+ci) | Language-fidelity pass rate (`language_fidelity@1`, strip_math, subset all) | `cp4-dllm-mgsm/summary_language_fidelity.csv [setting, lang, reading=strip_math, subset=all] lpr, lpr_lo, lpr_hi`. Qwen: `bench.py score --metric language_fidelity@1` on cp3-ar-mgsm (no GPU) | L2R es 97.0% [94.5, 99.0], en 97.5%; PARD es 97.5% (file); Qwen missing | S6 | exp1 |
| B23 | `nld.dacc.pooled10.{est,ci}`; `nld.dacc.pooled9noja.*`; `nld.dacc.lo.min{,.nobn}`; `nld.dacc.chance11` | Pooled PARD − AR accuracy over ten languages (Telugu out), resampling the 200 ids jointly | `nemo-a-mgsm` + `nemo-b-mgsm11` items.csv, 10,000 resamples | +0.5 [−1.2, +2.2]; without ja −0.11 [−1.83, +1.61] (7a RC); widest lower bound −10.0 (bn), −6.0 without bn; 0.43. Existing `nld.dacc.min` is the minimum *estimate* (−3.0), not the widest bound | Abstract, S1, S7 | nem |
| B24 | `nld.corr.{all,ten,eight}.ci`; `nld.corr.{all,eight}.spearman`; `nld.corr.acc.{nine,eight}`; `nld.corr.nine`; `nld.corr.ten.swnocut`; `nld.corr.outcost` | Correlation intervals (Fisher); Spearman (registered P5); r with AR accuracy; r with output cost | `nld.corr.*` with n = 11 / 10 / 8; per-language `nld.*` keys; items.csv | [−0.90, −0.09], [−0.84, +0.26], [−0.86, +0.43] (7a, 7e; 7n slightly different); Spearman (8) −0.64; Spearman (11) ≈ −0.50 (8e, from rounded values); r(acc) +0.96 / +0.85; r(cost, 9) −0.65; r(10) −0.66 with Swahili untruncated; output cost −0.80 / −0.86 (7a RC) | S7, App A | nem |
| B25 | `ft.dtpf.m2-m1.es.{est,ci}`, `ft.dacc.m2-m1.es.{est,ci}`; `ft.q2.verdict`, `ft.q3.verdict.{m1,m2}`, `ft.q.delta` | Registered fine-tune checks (M2 vs M1; English M2 vs M0) and their verdicts; existing: `ft.dacc.m2.en.*` | `ft-es/checkpoint-1/tables/report-20261205T183436Z/q2.csv [comparison=M2 - M1] tpf_difference, tpf_ci_lo, tpf_ci_hi, acc_difference, acc_ci_lo, acc_ci_hi, verdict`; `mgsm-en_q3.csv [M2 - M0 / M1 - M0] verdict`; δ = 5 pp (ft-es prereg §8) | +0.34 [+0.28, +0.40]; 0.0 [−5.5, +5.0]; `more_tpf_quality_loss_not_ruled_out`; `forgetting_not_ruled_out` (M2); `no_detectable_forgetting` (M1); English −2.0 [−6.0, +2.0] (verified) | Abstract, S1, S7, Table 6, S8, Lim 9, App A | ftes |
| B26 | `ft.train.tokens.epoch`; `ft.data.tokens{,.prompt,.target}`; `ft.train.tokens.answer`; `ft.curve.p25.epochs` | Unique training tokens (existing `ft.train.tokens` = 6.1 counts tokens processed) | Cumulative tokens at step 225 in `ft-es/training/runs/m2/log.jsonl`, or a count over the 7,206 training examples; `ft-es/data/data/filter-v1.manifest.json` | 2,042,277 (7e, log); 2,159,005 = 543,445 + 1,615,560, validation included (8e); ≈1.5 M answer tokens (7e, prorated); ≈0.75 epoch (D16) | S1, S7, App G | ftes |
| B27 | `ft.dwb.m2.es.{est,ci}` (+ m1) | M2 − M0 Spanish word breaks | `mgsm-es_differences.csv [comparison=M2 - M0, metric=broken_per_100]` | +0.01 [−0.09, +0.10] (file). The registry holds two definitions (`ft.wb.all.*` 0.22 → 0.23; `ft.wb.*` 0.21 → 0.17); pick one | S7 | ftes |
| B28 | `nld.tpf.pooled.pard.<lang>`; `ft.tpf.pooled.{m0,m1,m2}.{es,en}`; `ft.dtpf.pooled.m2.es.{est,ci}` | Tokens per pass under the pooled definition (Σ / Σ) | Σ `n_content` / Σ `nfe_to_last_content` in nemo-a / nemo-b and `ft-es-c1-mgsm-{es,en}` items.csv; paired bootstrap, 10,000 resamples | NLD es 2.25, en 2.33, sw 2.36, te 1.33; fine-tune 2.22 / 2.63 / 2.90, +0.68 [+0.60, +0.75] (3e, 7e RC) | S3, S7 | nem, ftes |
| B29 | derived `ft.m0repro.dacc.es`, `ft.m0repro.dtpf.es`; `rerun.m0pard.es.{flips,same}` | M0 discrepancy between experiments (83.5 vs 85.5) | Existing `ft.acc.m0.es`, `nld.acc.pard.es`, `ft.tpf.m0.es`, `nld.tpf.pard.es`; per-item join of `nemo-a-mgsm` and `ft-es-c1-mgsm-es` | −2.0; −0.02; 8 of 200 correctness flips; 89 of 200 with the same length and passes (3a RC) | S3, S7, Table 6, Lim 3, App D | ftes, derived |
| B30 | `ft.dchrf.first.{m1,m2}.{est,ci}`; `ft.chrf.first.{m0,m1,m2}`; `ft.flores.labelline.m0` | FLORES+ for the fine-tune under the first-line cut | `ft-es/checkpoint-2/tables/report-20261205T213740Z/flores-es_differences.csv [comparison=M2 - M0 / M1 - M0, metric=chrf]`; `flores-es_flores_rescore.csv chrf_official, n_after_label_line` | M2 +2.61 [+1.38, +3.90]; M1 +1.83 [+0.59, +3.09]; 13.10 / 14.93 / 15.71; 787 of 962 (file) | S7 | ftes |
| B31 | `ft.gap.{tpf,fpw}.{m0,m2,change}` (+ci) | es–en gap before and after tuning | `ft-es-c1-mgsm-{es,en}` items.csv, bootstrap over item ids | fpw ratio 1.270 → 1.165, change −0.105 [−0.141, −0.069]; tpf change +0.085 [+0.009, +0.161] (7a RC; 7e gives [0.006, 0.161]) | S7, S8 | ftes |
| B32 | `ft.val.{start,end.m1,end.m2}`; `ft.train.diverged`; `ft.loss.native.m2.{start,end}` | Held-out fixed-mask loss | `ft-es/training/logs/s2s3-chain.txt` l.10, 14, 16; m2 `log.jsonl` | 1.0942 → 1.0996 / 1.1062, diverged; 1.437 → 1.297 (file) | S7, App G, Lim 9 | ftes |
| B33 | `ft.clock.fused.b32`; `ft.clock.mem.{m0,merged}.b32`; `ft.clock.merged.{identical,diffitems}.{b32,b1}`; `ft.clock.m0active.b32`; `ft.clock.batch` | Wall-clock caveats | `ft-es/speed/phase2-b32/speed.csv [label] ratio_to_reference_mean, peak_mem_gib_p1`; `summary.md`; `pairs.csv` | 0.96; 10.0 vs 15.9 GiB; 123 / 200 and 25 / 50 identical; 0.49; B = 32 (file) | S7, Table 6, App G | ftes |
| B34 | `nld.tpf.pard.{sw,bn}.{nocut,cut}` (+n); `nld.dup.pard.sw.*`; `nld.noans.{ar,pard}.{te,bn}`; `nld.len.{ar,pard}.{bn,te}`; `nld.cut.{ar,pard}.ja`; `nld.ja.pardonly.cut`; `nld.std.dacc.{fr,th,ja}` | Swahili, Telugu, Bengali and Japanese diagnostics | `nemo-b-mgsm11/items.csv` (truncation flag, empty `mgsm_final_answer`, `n_content`); `T4_length_cuts.csv [AR / PARD, ja] truncated_pct` | sw 1.88 (n = 90) vs 3.04 (n = 110), duplicates 0.3 vs 13.0; bn untruncated 1.49; te no answer 109 / 120, ≈50 tokens; bn 323 vs 303; ja 9.0 / 6.0, 5 of 19; standard extractor fr −12.0, th −9.0, ja +12.5 (7a, 7e RC) | S1, S7, Fig 4, Table 8 | nem |
| B35 | `extr.disagree.mgsm.{qwen,l2r,pard}.{es,en}`; `nld.smoke.{flex,final,dollar}.{en,es}`, `nld.smoke.n` | Extractor disagreement per cell; smoke-run extractor rates | items.csv, standard vs `mgsm_final_correct`; literals in `vault/30-experiments/2026-11-28-nemotron-smoke.md:121-133` | Qwen ≥ 21 en and ≥ 11 es; FD 3–6 per cell (6a lower bounds); 66 of 800 (outline, script outside the repo); smoke flexible 0.05–0.14 vs final 0.89–0.92 | S3, S6, Lim 2 | exp1, nem |
| B36 | `flores.cut.{l2r,qwen,k1,k4,pard}.{es,en}` | FLORES+ outputs shortened by the first-newline cut | `flores_newline_chars_dropped > 0` in cp1 / cp3 / cp4 FLORES+ items.csv | L2R 176 vs 58 of 962; Qwen 84 vs 55 (3a RC) | S3, S6 | exp1 |
| B37 | `t37.tip.{uniform,adversarial}`; `c2.pooled.qwen.{es,en}.permulti`; `wb.anyflag.{k1,k4}.en`; `t37.wordshare.<bench>.k{1,4}.*`; `r3.conflict.{es,en}`; `det.fa.flores.*`, `det.recall.inject.*` | Detector diagnostics | Derived from `wb.pooled.*` and `t37.pooled.lo`; `cp3-ar-*` items.csv; `checkpoint-0/tables/word_rule_agreement.json share_steps_conflict_changed`; new CPU checks on references and injected splices | p > 0.18 / > 0.38 (3a, from point estimates); Qwen 0.48 vs 3.91 (8e RC); IFEval 71–80% of pooled words (3a) / 74% (3e); conflict 26.5 / 5.3 (verified) | S3, S4, Lim 1, App B, App E | exp1 (r3: extra) |
| B38 | `t37.pooled.se`, `t37.pooled.ci90`, `t37.noreach`; `c1.{mgsm,ifeval}.diff.ci90` | Inputs to the registered decision rule | `checkpoint-1/tables/table37.csv [scope=pooled] se, ci90_low, ci90_high`; pilot table in `checkpoint-1/RESULT.md`; items.csv for C1 | SE 0.6534; CI90 [6.69, 8.84] (half-width 1.07); No-reach 2.15; IFEval CI90 [−2.85, +7.74]; MGSM [−23.5, −5.5] (4e RC) | S3, S4 | exp1 |
| B39 | `design.c2.resamples`; `design.val.{precision,recall,kappa}`; `design.sheet.*`; `ifeval.es.{difflists,difflang}`; `llada.*.steps.*`; fine-tune literals `ft.train.{micro,wd,clip,seed}`, `ft.loss.{temp,topk,eta,rho,frontier}`, `ft.data.{src,rej}.*` | Literals | `numbers_exp1.py:113`; `spec.md:663-665`; `prompt-final.md:128-132`; `annotation-det2/README.md`; `spec.md:832`; `checkpoint-1/RESULT.md:126-133`; ft-es manifests; `losses.py:26-31` | 4,000; bars 0.80 / 0.80 / 0.60 (spec) vs 0.80 / – / 0.60 (prompt); sheets 100 / 50 / 50 + 50; planned 400–800; 64 / 541; 18 / 31 | S3, App A, B, G | design (fine-tune literals: ftes) |
| B40 | `tpf.{mgsm,ifeval}.arm.{plain,opw,rp,nap,sb}.{es,en}`, `shortfall.*`; `dose.same.mgsm.{es,en}` | Tokens per pass of each arm; share of items where PARD and L2R give the same output | `checkpoint-2/tables/table38.csv [Scope, Arm, Lang] tpf_content, shortfall`; `checkpoint-4/analysis/tables/dose.csv share_same_output_proxy` | MGSM es plain 1.859, opw 1.819; IFEval 1.874 / 1.800; shortfall 2.4% / 5.1%; same output 0.30 / 0.86 (file; D18) | S5, Fig 3, S6, App E | exp1 |
| B41 | `fert.nld.{es,en}.multi`, `fert.nld.ratio.multi`; `cost.{qwen,llada}.es`; `nld.share.mgsm.{k2,k4}.*`; `nld.flores.{pre,short,trunc}.*` | NLD-3B tokenizer and FLORES+ output diagnostics | `scripts/fertility.py` and `token_cost.py` (tokenizer only); nemo-a items.csv and word rows | fertility not computed; output share 22.9–24.0 vs 7.1; preamble ≈58% vs 16%; short outputs 27–40%; truncation 64–67% vs 11–15% (4a RC, crude heuristic) | S3, S4, Table 3 | nem |
| B42 | `lit.pard.vs_conf`, `lit.pard.l2r_gap`, `lit.xu.k1`, `lit.xu.fdv2.{sb4,sb32}`, `lit.xu.{llada.max,dream}`, `lit.makarov.{order,par}.pm`, `lit.makarov.l2r`, derived `lit.makarov.pard_minus_thr`, `lit.nld.vs_fdv2.ratio`, `lit.fdv2.{gsm8k,math,avg,ifeval15}.{ntp,dllm}`, `lit.fayyaz.chrf_r` | Literature numbers | `bib/group1-reading.md`, `group3-reading.md`, `round1-additions.md`; existing `lit.nld.stage{1,2}`, `lit.fdv2.tokens`, `lit.makarov.{pard,thr}` | 4.4; 0.5; 0.28; 6.13 / 13.65; 2.80 / 6.32 (**not in the logs**); ±1.9 / ±0.9; 87.1; +1.9; ≈230; GSM8K 84.1 / 83.7 and MATH 72.0 / 61.6 (**not in the logs**); −0.81 | S2, S4–S7 | lit |
| B43 | `cost.ft.cp2`; derived `cost.total` | Compute | `ft-es/checkpoint-2/COST.md:13` | 1.74 L4-h; total 77.3 without it (8a) | App H | extra |
| B44 | `cooc.k4.inword.{es,en}`; `order.{k1,opw}.es.{inorder,outorder,share}` | Share of same-pass committed pairs inside one word; breaks by within-word reveal order | Traces (`reveal_fwd`, `char_span`) and word rows | cooc not computed; at k = 1, out-of-order words are 18% and hold 50% of breaks; opw 22% / 43% (5a RC, no interval) | Abstract, S1, S5 | exp1 |
| B45 | `convdata.es.ub95` | Upper bound on the Spanish share given 0 of 1,600 | 3 / 1,600 (rule of three; the sample is clustered) | ≈0.2% (6n) | S6 | derived |
| B46 | `nld.corev.mgsm.{k2,k4}.{corev,nocorev}.{es,en}` | NLD-3B co-reveal split | `nemo-a-mgsm/metrics/broken_words@2/*k{2,4}-b32-s0.jsonl` (`co_revealed`) | k4 24.2 vs 19.1 (co-revealed); 4.6 vs 4.4 (not); k2 10.1 / 12.8 (4a RC) | S4 | nem |
| B47 | `fpw.ratio.{mgsm,flores,ifeval,pooled}.{k1,k4,thr}`; `fpw.gapchange.pooled.ci` | es/en ratio of passes per word; paired interval of the Threshold − k1 change | Derived from `fpw.*` (unrounded values: `cost_per_cell.csv gen_forwards_per_word`); items.csv `nfe_gen / out_words` | 1.11 → 1.56; 1.38 → 1.57; 1.23 → 1.17; pooled 1.23 → 1.28; k4 1.46 (4a) | S4, Table 4 | exp1, derived |
| B48 | `batchid.{k1,k4,qwen.es,qwen.en,nocache.es,nocache.en}.{identical,n}`; derived `clock.{en,es}.shrink` | Batch-identity checks | `checkpoint-0/tables/batch-effect-k{1,4}.json`, `extra-ar-b1-vs-b16-{es,en}.json`, `check-d-nocache-*.json` | 16 / 100, 8 / 100, 24 / 48, 19 / 48, 8 / 48, 16 / 48 (verified); 2.23 vs 2.19 | App D, S3, Lim 3 | exp1, derived |
| B49 | optional: `gap.*.logodds`, `overlap.mgsm.l2r.*`, `len.mgsm.*.words`, `pilot.b{1,16}.wball.k4.*`, `ft.fpw.{m0,m2}.es`, `ft.d2b.disagree` | Context numbers | `analysis/style/mgsm_overlap.csv`; `lengths.csv mean_out_words`; `checkpoint-0/RESULT.md:150-155`; `mgsm-es_side_by_side.csv`; `d2b/argmax-summary.csv` | see 6a W3, 3a, 7n, 7e | various | various |

B19 was merged into B18.

**Values declared wrong in their current use** (the stored values are correct):
- `ft.train.tokens` (6.1) is used as a data size.
- `ft.curve.p25.tokens` (1.5) is read as "a quarter of the data".
- `c2.share.*` (k = 1 shares) is combined with k = 4 rates.
- "10,000 resamples" is claimed for `c2.*`.
- `nld.design.batch` is cited for the fine-tune speed run.
- `ft.cost.l4h.m{1,2}` (4.17 / 4.21) come from a vault note; the logs give 4.13 / 4.16.
- `[[design.fd.batch]]` is used for Qwen.
- The S3 tokens-per-pass definition is applied to `nld.tpf.*` and `ft.tpf.*`.

`analysis/check.py` reported 2,473 entries and 0 problems when the reviewers ran it.

---

## C. Registration and deviations

### C.1 What was registered

**Experiment 1, frozen preregistration**
- File: `specs/comparison_experiment/spec-final/preregistration.md`.
- Approved by Ciro on 2026-11-02 (commits `473cd5a`, `12837fa`; 8e read the frozen file at `ea75b8c`).
- Header "Status: draft"; the approval-SHA field is blank (l.3–4, verified).

What it registered:
- **Q3a.1 (l.115–120):** score difference-in-differences, k = 4 vs k = 1, es − en.
  - Per model × benchmark: MGSM accuracy, FLORES+ chrF++, IFEval prompt-level strict.
  - δ = 5 pp / 2 chrF++; Holm m = 5 (Fast-dLLM v2 × 3 + LLaDA × 2).
  - Secondary, with no decision: k = 2 and k = 8 (l.120).
- **Q3a.2 (l.122–126):** word-break difference-in-differences, per model × benchmark.
  - δ = 1 per 100 words; m = 5; Yes = Holm-adjusted p < 0.05.
  - Metric: all subtypes, repetition included.
  - Precondition: the validation gate; otherwise exploratory "only for the failing language's contrast" (l.126).
- **Q3b.1 (l.153–164, Holm m = 4) and Q3b.2 (l.166–174, m = 8):** one-per-word against co-reveal, against no-adjacent-pair and against the placebo, at k = 4 (`spec.md:488` "k = 4 [decided]"), with a score guard. Q3b.3 is also registered.
- **Not run or not reported:** Q2.1–Q2.9, Q3a.4–Q3a.5.

Rules it set:
- §5.1: FLORES+ first-newline cut.
- §5.2 (DT5): flag contrasts whose truncation rates differ by ≥ 5 points, and report a sensitivity that drops truncated items.
- §5.9: "Nothing else is excluded" (l.276).
- §7: what the pilot may set (variance, timing, MGSM cap, LLaDA EOS (§7.6), E3a-2 grid, AR parity). "Pilot outputs are not used to test any hypothesis."
- §7.9: tune the Zipf τ on human labels.
- spec §2.4: batch 1 for quality runs.
- Sensitivities: a per-item-mean rate; IFEval without `language:*` / `length_constraints:*` (`scoring/quality.py:13-16`).
- Validation bars: precision ≥ 0.80, recall ≥ 0.80, κ ≥ 0.60, with 400–800 unflagged words planned (`spec.md:663-669`, verified).

**Experiment 1, checkpoint plan (worker instructions)**
- File: `specs/comparison_experiment/worker/prompt-final.md`. A copy at `draft-checkpoints/worker-prompt-final.md` has different line numbers.
- Content:
  - quality is a descriptive guard (l.130 / l.134);
  - one decision contrast, pooled over the three benchmarks as a ratio of sums (l.136–138);
  - rule: No if the 90% CI lies inside ±1; Yes if the 95% CI lies above 0; Reverse; otherwise Inconclusive (l.142–146);
  - bars: precision ≥ 0.80, κ ≥ 0.60, "Recall is not estimated" (l.128–132);
  - Zipf: "Do not tune it";
  - LLaDA 25% "arbitrary" (l.102); batch 16 (l.94).

**Experiment 1, timeline**
- Pooling: commit `167f768`, 2026-11-06 (8e); `table37.py:19-21` says "Ciro, 2026-11-08".
- Decision labels dropped: 2026-11-06 (`draft-checkpoints/README.md` l.41).
- Metric change: `325ecdb` (code) and `cfe52bf` (prompt), 2026-11-09 22:53 −0300.
- Pilot cp0: 2026-11-09 19:28–23:36 UTC.
- Launch: commit `6276f06`; cp1 from 2026-11-10 02:32 UTC.
- Arms moved to k = 2: 2026-11-12, `320e46c` (ADR-0014; `prompt-final.md` l.223), after the cp1 k sweep.
- Deviation log Part 2 is empty (`spec-final/deviation-log.md` l.280–286).

**Checkpoint 4 (L2R vs PARD)**
- File: `specs/comparison_experiment/checkpoint-4/preregistration.md`, "Status: draft", 2026-11-18; revised 2026-11-20 "before any run".
- Its §1 (l.11–16) quotes the stored PARD MGSM / IFEval results from cp3 (2026-11-14/15). L2R and PARD-FLORES+ ran on 2026-11-21.
- Questions: Q1 (L2R − PARD, es) and Q2 (the interaction) (l.59–61).
- Tests on FLORES+ only: scores, and word breaks ("tested (secondary)").
- MGSM / IFEval: "Descriptive, and estimate (too few items to test)" (l.86); the expected interval contains 0 and 2 (l.96); power 8–10% (l.93).
- Relevance thresholds 2 pp / 1 chrF++ (l.134–137). δ 5 pp / 1 chrF++ / 0.25 breaks, with effect-first labels (l.136–138, 151, 167).
- "Reported, not tested": the decomposition, the share (Reading 4, l.198), the square, the dose (l.65–67). Reading 3: FLORES+ is read with the dose (l.188).
- "'The model part' is always written as 'what remains relative to L2R'" (l.203). G(L2R) mixes weights, objective and mask context (l.66, l.295).
- The replicate was expected to show cross-VM reproducibility (l.226).
- The English confidence-cell anomaly is "not explained" (l.301).
- Descriptive outcomes: language fidelity (l.72), length / cap (l.69). Caveat H11: truncation (l.344).

**Nemotron**
- File: `specs/nemotron_experiment/preregistration.md`, frozen 2026-11-28.
- 3B named; 8B a non-goal (l.21, l.27).
- Paired decoder − AR anchor differences, with no decision labels.
- L2R → k = 4 as the counterpart of Table 37 (l.45).
- L2R gate rule (§5).
- Predictions P1–P5; P5 by Spearman (l.84–92).
- Fertility smoke: 20% vs 33% (l.86).

**ft-es**
- File: `specs/ft_es_experiment/preregistration.md`, "draft, not frozen" (l.3).
- Written by Claude Code on 2026-12-03 from the design Ciro approved on 2026-12-01; no human review.
- The freeze condition (Ciro's and Juan's predictions) was dropped on 2026-12-04, after S3 (l.106–108).
- §4: tokens per pass = mean over items.
- Questions:
  - Q2 (core): M2 vs M1, tokens-per-pass CI > 0, accuracy lower bound ≥ −δ, δ = 5 pp.
  - Q3: English vs M0.
  - Q4: checkpoints at 25 / 50 / 75 / 100% of *steps*; "no data threshold declared".
  - Q5: FLORES+.
  - Q6: the τ sweep (H3). M0 at τ 0.6 / 0.55 was added on 2026-12-09 (`specs/paper_gaps/preregistration.md` §4).
- A human-corrected Q2 verdict after a blinded extractor audit was planned and not produced.
- Timing was planned for M0, M1 and M2; M1 was never timed.

### C.2 Deviations Appendix A must contain

| # | Deviation | Evidence | In current App A? |
|---|---|---|---|
| 1 | Metric dropped repetition. The change also covers `\p{L}+` words (2026-11-08), det2 (2026-11-10) and the IFEval 28-pair exclusion (same commit); the +13.92 (1,653 pairs) includes both. The decision rested on the pilot (13.21 vs 9.13), so write "in the main runs, repetition…" | `table37.py:7`; `325ecdb`; `spec.md:140-143`; `broken_words_v2.py:6-30`; `checkpoint-1/RESULT.md:13` | Yes (dev. 1); correct it |
| 2 | Validation precondition unmet. State the bars; the two documents differ on recall | `spec.md:663-669`; `prompt-final.md:128-132` | Yes (dev. 2); add the bars |
| 3 | Holm family (m = 5, per benchmark) replaced by one pooled contrast with an interval rule | prereg l.122–126; `prompt-final.md:136-146` | Partly (dev. 3) |
| 4 | Placebo implementation; it ran at k = 2, not k = 4. Keep one description, shared with App E | `spec.md:497`; `grouping.py:106-153` | Yes (dev. 4); add k |
| 5 | Machines: the replicate was expected to show cross-VM reproducibility. Add arms vs the k = 2 reference and the Qwen anchor vs the confidence rows; define "replicate" | cp4 prereg l.226; `checkpoint-2/RESULT.md:13`; `checkpoint-4/RESULT.md:38-46` | Partly (dev. 5) |
| 6 | Model size: "The plan of the first experiment named the 8B (`spec.md:19,57`); the Nemotron experiment registered the 3B (l.21, 27)" | — | Yes; reword |
| 7 | Pooling over benchmarks (2026-11-06 / 2026-11-08) | `167f768`; `table37.py:19-22` | No |
| 8 | Q3a.1 registered but reported as descriptive; its FLORES+ part is unreported | prereg l.115–120; `prompt-final.md:130` | No (App A lists it as "not registered") |
| 9 | Q3b registered at k = 4, run at k = 2 post hoc; labels dropped; the k = 4 opw / rp cells are unreported | prereg l.153–174; `320e46c`; ADR-0014; `draft-checkpoints/README.md` l.41 | No (App A lists it as "not registered") |
| 10 | LLaDA left the decision family: 25% subset, batch 1, no IFEval, descriptive | Q3a.2; `prompt-final.md:98-103`; `checkpoint-1/RESULT.md:157-158` | No |
| 11 | Batch 16 instead of 1 for quality runs | spec §2.4; `prompt-final.md:94` | No |
| 12 | Zipf τ fixed at 1.5, not tuned | prereg §7.9 (l.296); `spec.md:144,668` | No |
| 13 | IFEval 28-pair exclusion, against "Nothing else is excluded" | prereg l.276; `spec.md:832` | No |
| 14 | Bootstrap stratified by benchmark; C2 at 4,000 resamples | `numbers_exp1.py:113` | No |
| 15 | k = 8 secondary run but unreported | prereg l.120; `ksweep-k8/` | No |
| 16 | DT5 flag / sensitivity unreported; per-item-mean sensitivity not implemented; IFEval language / length sensitivity unreported | prereg §5.2; factsheet §7f; `quality.py:13-16` | No |
| 17 | LLaDA FLORES+ EOS setting chosen by default, not by the pilot rule | prereg §7.6; `checkpoint-1/RESULT.md` deviation 4 | No |
| 18 | Q2.1–Q2.9, Q3a.4–Q3a.5 and Q3b.3 not run or not reported | prereg | No |
| 19 | Deviation log empty | `deviation-log.md:280-286` | No |
| 20 | Annotation sheets: 50 unflagged vs 400–800 planned; the flagged pool includes duplicates | `spec.md:665`; `annotation_sheet.py:72` | No |
| 21 | Cp4 written after PARD MGSM / IFEval were observed. Unreported registered items: FLORES+ Q2, FLORES+ word-break tests, the share, the IFEval decomposition, language fidelity. The "what remains relative to L2R" commitment was not kept (or rewrite, E2) | cp4 prereg l.11–16, 72, 198, 203; `checkpoint-3/RESULT.md:3` | No |
| 22 | Nemotron: P1–P5 and the L2R gate unscored; rise measured k = 2 → 4 instead of L2R → k = 4; Pearson instead of the registered Spearman | nemotron prereg l.45, l.84–92 | No |
| 23 | ft-es never frozen; predictions dropped; Q4 registered as steps but presented as data size; no human-corrected Q2 verdict; M1 untimed | ft prereg l.3, l.106–108, §4, §5 | No (App A says "registered") |
| 24 | Spec-final approval SHA blank; cp4 and ft-es headed "draft" | spec-final l.4 | No |

### C.3 Where reviewers describe the registration differently

- **Pooling date.** 8e gives `167f768` (2026-11-06). 3e gives `table37.py` "2026-11-08", before the pilot. 3a says the prompt was narrowed on 2026-11-09 (`cfe52bf`). Verify.
- **Metric commit.** `cfe52bf` vs `325ecdb`: both exist, 5 s apart (prompt vs code). Not a contradiction.
- **"Pooled BW" in Q3a.2.** It may mean pooled subtypes, not pooled benchmarks (3e). Verify.
- **Validation bars.** `spec.md` sets precision, recall and κ; `prompt-final.md` drops recall.
- **Canonical copy.** `worker/prompt-final.md` or `draft-checkpoints/worker-prompt-final.md`?
- **Q3a.2 precondition.** App A, 4a and 4n read it as making the whole label exploratory. Prereg l.126 says "only for the failing language's contrast".
- **Cp4 tests.** 1a counts only the FLORES+ score Q1 / Q2. 8e adds the FLORES+ word-break tests (verified).
- **Grouping contrasts.** 1a, 8a and 8n follow App A (not registered). 1e, 3a, 5a, 5e and 8e cite Q3b at k = 4. Only 5a gives the LLaDA scope of Q3b, and only 5e gives Holm m = 4.
- **Decomposition.** 1e and 1n call +15.0 registered. 6e says "registered as a reported estimate, not a test".
- **Q1 threshold.** 2 pp is the relevance threshold and 5 pp is δ (`q.threshold.pp`, `q.delta.pp`). Both are true; the paper must say which reading it uses.
- **Why the arms are exploratory.** 5a: the validation gate. 5e: the labels were dropped on 2026-11-06.
- **ft-es timing.** "Written before evaluation" (7a) and "before training" (7e) are both consistent with the dates.

---

## D. Disagreements and doubtful reviewer claims (verify before acting)

### D.1 Reviewers disagree

| # | Issue | Positions | What to verify or decide |
|---|---|---|---|
| D1 | Upper bound (X12) | 4a, 4e, 4n, 5e: wrong per the code. 5a W9, 5n: restore it | Verify `broken_words_v2.py` l.88, 109, 639–645 |
| D2 | Pace control (A.5 #7) | 5a reads the code as a misdescription; 5e rates the text OK | Read `grouping.py` `RandomPaced.select` l.165–222 |
| D3 | Fragility size | 4a: ≈1.4× per checked word. 1a, 5x, 8n: 2.2× and 0.8× with the paper's denominator | Choose the denominator first (B6) |
| D4 | Abstract rewrite | 1n keeps phrases that 1a / 1e flag ("preregistered the main contrasts", "removes the rest", "keeps its AR accuracy in ten languages", "saves fewer … outside English") | Prefer 1a's |
| D5 | S5 l.75 "on word form we can" | 5a / 5e: false within the square. 5n: true via S4's +7.75 | Choose a rewrite |
| D6 | "Repairing word form" | 5n: retitle and move after the square. 5a: keep "separate outcomes". 5e: drop causal wording | Choose |
| D7 | Floor 3.91 vs 2.41 | 5n: R3 leakage. 5a / 5e: `mechanism.csv` (87 of 7,072). The scopes differ: 3.91 is three benchmarks, k = 2 arms, other VM; 2.41 is MGSM + IFEval at k = 1 (pooled k = 1 is 2.36) | Compare on one scope |
| D8 | "Shrinks sooner in Spanish" | 8e: wrong. 8n: keep, hedged | Choose |
| D9 | "Five times" | 5.7× on references (8e, 8n) vs 7.3× in outputs, or 17.4× in total (8a) | Choose |
| D10 | Widening range and headline planner | "10 to 15" (L2R, both extractors) vs "10.0 to 16.5" (includes PARD with the standard extractor) | Choose |
| D11 | L2R − PARD figure | MGSM +1.0 [−2.5, +5.0] (8a) vs pooled +0.72 (8e, 8n) | Choose |
| D12 | −0.59 chrF++ | 7a / 7n: a real cost, below threshold. 7e: depends on the scorer, and M1 loses more | Choose |
| D13 | Fine-tune placement / "recovers part of it" | 7a / 8a: appendix or drop. 7n: keep. 7e: some support (B31) | E6 |
| D14 | Cause of the Swahili value | Truncation (7a) vs loops (7e, measured duplicates) vs uninspected (7n) | Inspect |
| D15 | Rule for the 8 languages | Cap / extractor rule (7a) vs AR accuracy < 50% (7e). Same subset; Bengali's low value survives untruncated (1.49) | Choose |
| D16 | Unique tokens | 2.04 M (log, 7e) vs 2.16 M (manifest incl. validation, 8e) vs ≈2.0 M (7a). 7n's rewrite still says 6.1 M | Re-derive |
| D17 | AR identity count | 48 prompts counted twice (7a) vs 32 prompts at B = 1 and 32 (7e) | `ft-es/checkpoint-1/adapter_acceptance.json` |
| D18 | Tokens per pass per arm | Three sets of values (5a `table38.csv`; 5e `summary.csv`; 5n `RESULT.md`, mismatched) | Use `table38.csv` |
| D19 | Language identifier for the conversion data | fastText (6n) vs langdetect (6e; `nemotron_language.py` l.7, 28) | Check the script |
| D20 | Non-English conversion records | "17 of 200 inputs" (6a) vs "30 fields" (6e). Both match `nemotron/language.csv` | Pick one wording |
| D21 | Duplicate intervals | Qwen standard gap [−2.50, +9.01] (`style/gaps.csv`) vs [−2.0, +9.5] (paper bootstrap). FLORES+ Q1 [+0.29, +0.50] vs [+0.30, +0.51] | Register one source each |
| D22 | Makarov default-window numbers | 84.8 / 86.7 / 87.1 (2a, logs) vs 85.4 / 86.6 "Table 3" (2e #29; the logs place these at B = 128). 5a Q5's 82.0 / 79.4 have no file | Verify the table numbering |
| D23 | What a "word" is in passes per word | 4n: `\S+`. Code (`items.py` L71–77): `\p{L}+` | Follow the code |
| D24 | Fig. 2 bars | 4n's caption says paired; 4e says per cell | Follow 4e |
| D25 | Small mismatches | Loops 28.2 (4a) vs 28.3; IFEval drop 19.2 (4n) vs −19.1; Fisher intervals 7n vs 7a / 7e; +2.62 vs +2.61; multiplicity over 11 vs 10 languages | Use registry values |
| D26 | Newcomer errors | 3n says IFEval tpf 1.67 / 1.57 is unregistered; it is (`tpf.ifeval.thr.*`). 3n asks whether Qwen's 79.0 and 89.5 come from the same outputs | Verify before writing "same outputs" |
| D27 | Table 2 "not measured" | 8e: B. 3a: M | Severity |
| D31 | Severities set by your definitions | S2 tokenization sentence (2a contradiction; 2e moderate; 2n ambiguity); "removes both mechanisms" (8e WRONG; 8a WORDING); S6 "registered this contrast" (6e WORDING) | — |

### D.2 Claims about cited papers that are not in the reading logs

Read each passage with pymupdf and add it to the log before citing it:
- PARD §3, "pure AR performs worst on LLaDA" (2e).
- Xu & Cai:
  - LLaDA ≤ 2.80% vs Dream 6.32% (2a; used in S4);
  - the §2.3 judge procedure (4a);
  - the rise with sub-block size (8a).
- Lee & Choi, "intent-triggered anchoring" (2a; abstract only).
- Makarov §7's frontier family, and Zheng et al. 2025 (2a; unread).
- LSP's CJK claim (abstract only).
- Fast-dLLM v2: GSM8K 84.1 / 83.7, MATH 72.0 / 61.6, GSM8K 71.4 → 84.1 (6a, 6e); its A.3 "masked-token-only loss" (3e).
- Fu et al. §3.3: only the `losses.py` docstring backs it (2a, 7a, 7e).
- dParallel 256 → 30 steps; d3LLM "up to 10×, rank 256" (7a).
- LLaDA-Instruct blocks of 32 (3e, from the PDF).
- The PARD paper's 83.6 / 82.5 / 83.8 (5a; only via cp4 l.301).
- Fayyaz: the "double multilingual tax" quote (8a) and "AR costs one pass per token" (1a).
- 1a's list, attributed to the reading logs without lines:
  - Xu & Cai's Fast-dLLM v2 run;
  - Makarov's "same two models";
  - PARD +4.4;
  - CoDiLA "breaks down";
  - Su's retention result;
  - Rivera's seven languages.
- The Fast-dLLM v1 speedup passage is absent from the log (1e).

### D.3 Reviewer computations whose scripts are outside the repo

Every value marked RC in Part B. Named scripts:
- 6e: `recompute_gap.py`, `between_models.py`.
- 5a: `order_check.py`, `opw_nap.py`, `opw_rp_k4.py`, `square_interaction.py`.
- 5e: `s5_recompute.py`, `s5_extra.py`.
- 7a: `s7_checks.py`.
- 7e: `recompute_s7.py`, `recompute2–5.py`.
- 8a: the k = 1 → Threshold pipeline (2,000 resamples).

Other reviewer computations:
- 4a: ratios, checked-word shares, sensitivities, the NLD co-reveal split and preamble share (a crude keyword heuristic).
- 3a: the non-repeated denominator, truncation, newline cuts, the tipping point, flips, and "no git diff in decoding code".
- 8e: P4 / P5 from rounded values; Qwen per-multi.
- 1n: pass ratios 0.418 / 0.419.
- The outline's extractor counts (66 of 800; 14 of 14).

### D.4 Other claims to treat with care

- "Spanish inflection lowers recall" is a hypothesis.
- Software versions (8a) are unverified.
- The H2–H4 cost of ≈5.3–5.5 L4-h (8a) is unverified.
- M0 at τ 0.7 ≈ 3.03 is a hypothesis in the gap-run prereg, not a result.
- Spanish number formatting in `_numbers` (3a) needs confirmation.
- The English error examples "Egg sold sold" etc. (4a) cite no file.
- The Fig. 1 trace details (1n) are only partly backed by `generated/fig1_example.json`.

---

## E. Decisions for the human author

1. **Title.** "…: Causes and Remedies" comes from plan §4, framing A. Proposals:
   - 1a: "…: Word Boundaries, Decoding Order and the Model".
   - 1e: drop "Causes and", or use "Mechanisms and a Fine-Tune".
   - 7a, 7n, 8n: drop "Remedies".
   - 8n: if Limitation 7 moves up, the first claim should say "confidence-ordered", not "parallel".
2. **Central claims.**
   - The plan (§4 A; §5.1 §6) says checkpoint 4 rules out the planner and the remainder "está en el modelo". Reviewers ask for "not explained by parallel commits" (X8) and want the causal "joint training" claim dropped (X4).
   - This changes contribution 2 (plan §3, rank 2) in the Abstract, Intro and Conclusion.
   - Decide whether to rewrite "lies in the model" or list it as a deviation from cp4 l.203.
3. **Order mechanism.** Ciro decided (outline §5 P4, 2026-12-09) to present it in §5 as a finding. Eight reviewers (1a, 1e, 1n, 5a, 5n, 8a, 8e, 8n) ask for hypothesis wording or a measurement (B44, CPU only).
4. **Framing against Makarov and PARD.** Confine the order / frontier claims to word form and Spanish (2a Q2). This affects the S5 headings.
5. **RQ1.**
   - Retitle it "Does Parallel Decoding Break More Spanish Words?" and state it as descriptive (4a W1 W5).
   - Split the headline into fixed k vs confidence order (8a W3). This touches R2.
6. **Fine-tune placement.**
   - Plan §5.1 writes §7 even with the τ sweep pending, and leaves open whether R7 stays in the main text until H3.
   - 7a and 8a: move it to an appendix as a pilot until H3. 7n: keep it, rewritten. 1a and 1n: drop it from the abstract.
   - Related: the S7 title and its "remedy" headings; "recovers part of it" in S8.
7. **k = 8.** Plan §5 excluded it as degenerate. 3a and 4e ask to report it because it was a registered secondary.
8. **Moves.**
   - Move k = 2 into the main text (4a W6, 8n).
   - Move the preamble paragraph to App C (6n, 8n).
   - Rebuild Table 4 as a full 2×2 table* (5n).
   - Move the facts behind the limitations into S3 (8a).
   - Fig. 4: plot Swahili hollow or drop it (the plan's default is to keep it with a note).
   - Drop the NLD FLORES+ row from Table 3 (4a).
   - Redraw Fig. 1 from Fast-dLLM v2 (1a Q7).
9. **Page budget.** The content runs onto page 9 against a limit of 8. The requested additions (design matrix, hardware paragraph, 2×2 tables) all cost space.
10. **Registration framing.**
    - Which document is "the registration": spec-final or the checkpoint plan (4a Q1)?
    - Publish anonymized, timestamped copies?
    - Call ft-es "registered" or a "draft protocol"?
    - Make App A a per-contrast table?
11. **GPU runs.** Ask first; the plan approved only H2, H3 and H4.
    - Extend H2 to the square's confidence cells, k = 1 and Threshold (5a W6 Q5; 8n).
    - Run NLD-3B's source AR model (Ministral 3 3B) on 400 MGSM items, to test "joint training" (6a W2 Q7; 8a W4 Q6).
    - Measure wall clock vs AR at the main batch size (8a Q8).
    - 5a suggests: FLORES+ arms, a word-blind pace control, a word-gated planner, PARD at other τ.
    - H3 gates the fine-tune claims.
    - No reviewer asks for a Bengali fine-tune.
12. **Human labelling.**
    - Detector (H1): precision per language with Wilson intervals by k; κ on the second sheet; ≈50 more flagged words from L2R / PARD; a rough miss rate. Recall cannot be estimated with 50 unflagged words (3a W1 Q5; 8e).
    - Extractors (H5), including disagreements and native scripts (6a W3 Q3; 7e A5).
    - Precision of the preamble heuristic (6a, 8e, 8n).
    - The human-corrected ft-es Q2 verdict.
    - Which validation bars to state.
    - Optional: an LLM-judge recall estimate (4a).
13. **Disclosure and release.**
    - The scope of AI use for checklist E1, and which numbers a human re-checked (8a).
    - Release items.csv and traces (gitignored today)?
    - FLORES+ gate, anonymized link, licences.
14. **Extractor policy.**
    - The outline decided: standard extractor for Exp 1, final-answer for Nemotron, and §6 does not claim that Fast-dLLM v2 improves in English over Qwen.
    - 6a W3 asks for per-language changes that show English moving +4 / −4; check this against that decision.
    - Cite lm-eval via Zenodo or via Biderman (3e: needs a human decision).
15. **Analysis choices made after seeing the data.**
    - The rule for the correlation subset, or drop the 8-language r (7a W5; 7e R3).
    - The fragility denominator (D3).
    - Tokens per pass for NLD and the fine-tune: recompute under one definition or define both (X11).

---

## F. ARR scores per section

| Section (reviewer) | Soundness | Contribution | Design | Limitations | Recommendation |
|---|---|---|---|---|---|
| Abstract + S1 (1a) | 3.0 | 3.5 | 3.5 | 3.0 | none given |
| S2 (2a) | 3.0 | 2.5 | 3.0 | 2.5 | none; "every fix is a rewording" |
| S3 + App A/B (3a) | 2.5 | 3.5 | 3.0 | 3.0 | none |
| S4 (4a) | 2.5 | 3.0 | 3.0 | 3.0 | none; "the descriptive finding holds" |
| S5 (5a) | 3.0 | 3.5 | 3.0 | 2.5 | none |
| S6 (6a) | 2.5 | 3.0 | 3.0 | 2.5 | none |
| S7 (7a) | 2.5 | 2.5 | 2.5 | 3.0 | major revision; fine-tune to an appendix until H3 |
| S8 + Lim + App (8a) | 2.5 | 3.0 | 3.0 | 2.5 | none; desk-reject risks: page overflow, missing E1 disclosure |
| **Mean** | **2.69** | **3.06** | **3.00** | **2.75** | |
