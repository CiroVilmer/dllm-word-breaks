# Section 5 (RQ2): evidence check, round 2

**Summary.**
1. Every number I checked matches its source. `check.py` finds 0 problems in 3,986 entries, and my recomputations match every point estimate.
2. Of the round-1 items, 15 are closed, 4 are partly closed and none is open. The rule descriptions (l.8–12) match `grouping.py`.
3. One new BLOCKER, at l.117: tokens per pass on IFEval.
4. Four new MAJOR items:
   - the registration is described wrongly (l.14–15);
   - l.15 calls every analysis exploratory, but l.51 reports a registered test;
   - the H2 rerun is described wrongly (l.110);
   - PARD is called "near" the AR level.
5. The rest are MINOR: scope words, a missing word-length control, and how the per-checked-word ratio is read.

**Recomputed.** I recomputed the following from the item files, the per-word rows and `mechanism.csv`, with 10,000 resamples and seed 0:
- the same-machine contrasts (`armsb`, `armrp`, `armnap`) and `arm4rp`;
- `c2.mi.*`;
- `wb.pooled.{l2r,pard,qwen}`, with their difference from the AR model and their Spanish minus English gaps;
- all of `sq.wb.*`, plus `sq.inter`, `q1wb.flores`, `order.*`, `mech.*`, the per-checked-word ratios and `tpf.*`.

Every point estimate and every computed interval is exact. The published `contrasts.csv` intervals differ from mine by at most 0.03, because the bootstrap draws come in a different order. My scripts are `r2_s5_{items,words,qwen}.py` in `C:\Users\cirov\AppData\Local\Temp\claude\s\256818131664\scratchpad\`. Values marked "mine" are exploratory and no human has reviewed them.

## Round-1 items

| Item | Status | Evidence |
|---|---|---|
| #27, #30, #38 | closed | The Table 4 caption says "goes from +2.22 ... to +0.16 [+0.09, +0.23]"; l.102 says "against −0.07"; l.116 says "did not measure wall-clock time" |
| #36; B; C | closed | Machines: l.16 and the Section 3 paragraph "Machines and determinism". k = 4 arms: l.32. Same-machine contrasts: l.26 |
| #13, #15, #18, #22, #34 | closed | l.36 "allows a gain of +11.5"; l.40 "98.8%"; l.41; l.52; l.103 |
| #1, #5, #6, #16, #35, §2 | closed | l.13 and l.26; the Fig. 3 caption matches the sidecar; the interval [2.04, 2.83] uses 10,000 resamples; l.108 "not a replication"; l.8 "predicted word" |
| #4, #39 registration | partly | see N2 and N3 |
| #29 causal wording | partly | l.99 still says "moving to the frontier raises" |
| #11 English 0.16 | partly | see N7 |
| #31 "costs accuracy" | partly | l.101 needs "in Spanish": the English step is −3.5 [−7.5, +0.0] |

## New problems

**N1 (BLOCKER), l.117.** "Spanish still gets fewer tokens per pass than English under PARD" is false on IFEval: l.115 gives 1.47 for Spanish against 1.46 for English. Fix: "On MGSM (1.76 against 2.25) Spanish still gets fewer ...; on IFEval the two are equal."

**N2 (MAJOR), l.14–15.** The text says "or minus \rpaced ... The registration set these contrasts at k = 4". The registered contrasts (Q3b.2 in `spec-final/preregistration.md`; Appendix A item 5) were one-per-word against no-adjacent-pair and against the placebo. Random-paced was not registered. Fix: "The registration planned one-per-word against no-adjacent-pair and the placebo at k = 4; we ran k = 2 after the main runs and added random-paced." Also call the stated refutation rule post hoc. The result survives the fix: the no-adjacent-pair contrast also excludes zero (−1.42 [−2.33, −0.50]).

**N3 (MAJOR), l.15 against l.51.** The FLORES+ word-break test at l.51 is registered: the checkpoint-4 preregistration (l.71 and l.167) sets δ = 0.25, and `word_breaks.csv` marks it "tested (secondary)". Fix l.15: "every analysis of the grouping rules and the square is exploratory". At l.51, add "beyond its margin of 0.25".

**N4 (MAJOR), l.110.** "A planned rerun on the second machine will test it" does not match the H2 draft (`specs/paper_gaps/preregistration.md` §2). The draft reruns Top-k at k = 2 and PARD on a new third VM, reruns no Threshold cell, and calls the cross-machine link a hypothesis. Appendix A Table 7 repeats the error. Fix: "A planned rerun of Top-k (k = 2) and PARD on a third machine will show whether the machines produce the same tokens; Threshold is not rerun."

**N5 (MAJOR), l.48 and the abstract.** Both call PARD's 0.42 "near" the AR rate of 0.17. But l.49 gives PARD minus the AR model as +0.25 [+0.18, +0.33], 2.5 times the AR rate. Fix: "L2R reaches the AR level (+0.05 [−0.03, +0.13]); PARD stays 0.25 above it, against 2.53 for Threshold."

**N6 (MINOR), l.52–53.** Both ratios are below one and their intervals exclude one. Section 4 says so; this section does not. "Near the false-alarm level" contradicts l.49 for PARD in Spanish. The real reason not to read the ratio is the English side: per 100 checked words, English breaks 2.50 (L2R) and 3.60 (PARD), below Qwen2.5-7B's 7.87 [4.00, 12.29] (mine; register it). Fix: "Both ratios are below one, but the English rates per checked word are below the AR anchor's, so we do not read the ratio."

**N7 (MINOR), l.29.** "No English contrast exceeds 0.16" is false for one-per-word minus the placebo: −0.28 [−0.56, +0.02]. Add "against plain Top-k". The placebo's interval ([−1.53, +1.18]) bounds the machine offset only to about ±1.5. The placebo is also not inert: it cuts co-committed words from 42.6% to 33.2%.

**N8 (MINOR), l.30–31.** The text calls no-adjacent-pair "blind to words", but under it only 7.5% of words still have co-committed pieces (`mech.nap.es.cocommit.share`): the pieces of a word sit next to each other. Add this share. Also add random-paced's 30.8%, which makes l.11's "keeps part of its word constraint" concrete.

**N9 (MINOR), l.41.** "(other machines)" is wrong for L2R, which ran on the same machine as the arms. Only k = 1 ran on the other machine. The comparison at l.45 (10.2 against 4.0) also crosses machines.

**N10 (MINOR), l.43–45.** Add a control for word length. The out-of-order excess holds within each piece count (mine). At k = 1:
- 2 pieces: 31.5 against 3.9;
- 3 pieces: 24.3 against 4.8;
- 4 or more: 15.7 against 1.7.

Under one-per-word: 32.3 against 9.9, 31.5 against 10.6, and 35.1 against 16.7.

**N11 (MINOR), l.35–36.**
- One-per-word minus the placebo on MGSM, within one machine, is +7.0 [−1.0, +14.5] (Fig. 3b). It allows a gain above +11.5.
- No-adjacent-pair's "+0.0" has the interval [−8.5, +8.5].

Print both.

**N12 (MINOR, citation), l.111.** "Both papers show ... keeps most of the parallelism" holds for Makarov (2.78 against 2.85 tokens per pass; `round1-additions.md` l.8). For Hou and Kwok the reading log gives only a speed-up over leftmost decoding. Attribute each claim to its own paper.

**N13 (MINOR), Table 4 caption.** For "word-break ... rows are exploratory", write "the word-break cells of L2R, PARD and the anchor". The k = 1 and Threshold values are published cells.

## Consistency

- **C1.** The abstract's "never commits two pieces of one word" needs "predicted": 0.3% of words remain co-committed.
- **C2.** The abstract's order reading lacks the word "hypothesis".
- **C3.** The introduction calls random-paced "a pace control"; l.11 says it keeps part of the word constraint.
- **C4.** Limitation 7 prints L2R − PARD ([−2.5, +5.0]); this section prints PARD − L2R.
- **C5.** The conclusion's "similar tokens per pass" holds on MGSM, not on IFEval (1.47 against 1.67).
- **C6.** Limitation 6 and Appendix A item 7 omit two cross-machine comparisons: k = 1 against the arms, and the k = 4 arms.
