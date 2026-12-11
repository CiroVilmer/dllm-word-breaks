# Section 6 (RQ3), round 2: evidence check

**Summary**
1. Every sampled number matches its source. I recomputed Table 5 (28 values), the standard-extractor gaps, the per-language changes, both interactions, `gap.fdvsnld.pard`, the disagreement counts and the cut and truncation shares from per-item files (paper's bootstrap), and checked 25 more published cells. `check.py` reports 0 problems.
2. Both round-1 blockers are closed: the FLORES+ scorer and the power reading.
3. Closure: 16 closed, 1 partly closed, 0 not closed. Statements about the registration match the checkpoint-4 preregistration, and citations match the logs.
4. New MAJOR: the FLORES+ share (0.05) uses as its denominator an extra gap that the last paragraph shows vanishing.
5. New MINORs: the † marking, the NLD "analogue", the power reason, two mismatches with other sections, and wording.

## Closure of round-1 items

| Round-1 row | Status | Sentence |
|---|---|---|
| 33 scorer (BLOCKER) | closed | "it scores the preamble and drops the translation" |
| 9 power (BLOCKER) | closed | "Both intervals contain zero and the threshold, as the registration expected" (N4) |
| 10 FLORES+ Q2 | closed | "+0.23 [+0.10, +0.36]" |
| 11 planner share | closed | "a share of 0.09 [-0.17, 0.36]" (N1) |
| 1 word form | closed | "close to the English ones ... unvalidated" (N6) |
| 17, 19 extractors | closed | "Only the gap of \qwen moves much with the extractor" |
| 5, 15 registration | closed | "tests the contrasts on FLORES+ ... only estimates them on MGSM and IFEval" |
| 8 dose | closed | "where \pard commits only 1.18 tokens per pass" |
| 23 NLD | closed | "We detect no widening, and the interval excludes one above +5.5" |
| 31 joint training | closed | "One reading, a hypothesis ... We cannot test it" |
| 26, 27 data | closed | "names no language"; "0 of 1,600 records that we sampled" |
| 28-30 citations | closed | "\fdv does not: 97.0%"; "keeps substantial multilingual ability"; "an average that is not lower" (N7) |
| 34-36 FLORES+ | closed | rescored on all 962 pairs; "exploratory" |
| Abstract | closed | "present with one token per step" |
| T5 caption | partly | the reference and validation caveats are now in; the † marking is incomplete (N2) |

## New problems

**N1 MAJOR.** "and 0.05 [0.02, 0.10] on FLORES+". The share is I / G(PARD) on the first-line score, where G(PARD) = +4.28 (`decomposition.csv`). On the translation line, G(PARD) = -0.41 [-1.12, +0.28] (`rescored_contrasts.csv`), as the last paragraph reports, so the denominator is mostly the preamble artifact. Fix: "... on FLORES+, on the first-line score, whose extra gap does not survive scoring the translation line (last paragraph)", or move this share to the appendix.

**N2 MINOR.** The caption says "except the one marked †", but l.20 and the introduction treat L2R's +15.0 as registered, and preregistration §3 registers G(PARD) = I + G(L2R). The prose cites the value as `decomp.mgsm.gl2r` (measured) and the table as `gap.fdl2r.std.extra` (exploratory). Fix: mark L2R's standard extra gap with † too, write "the two marked †", and align the registry.

**N3 MINOR.** "this change of decoder is the analogue of \ltr to \pard for \fdv". NLD's AR mode sets `diffusion_lm = False` (factsheet l.25), so AR to PARD also changes the attention. NLD L2R to PARD is +1.0 [-1.0, +3.0] against FD's +3.0 [-1.0, +7.0] (my recompute, final extractor). Fix: "the closest analogue, although it also changes the attention; from \ltr to \pard the gap of \nld changes by +1.0 [-1.0, +3.0]". NLD AR to L2R (-1.5 [-7.0, +4.5]) could go under "Mask context".

**N4 MINOR.** "because MGSM alone has little power". The pooled sample is 71% IFEval, which has 18-30% power (preregistration §4). Fix: "because neither MGSM (8-10% power at two points) nor IFEval (18-30%) resolves two points".

**N5 MINOR.** "What frontier parallelism adds is small and uncertain." Under the final extractor the share is 0.23 [-0.08, 0.73] (my recompute), and the FLORES+ contrast is present. Fix: "On MGSM it adds at most +5.5 of the 20.0 points, with its sign unresolved".

**N6 MINOR (consistency).** l.6 says the Spanish breaks of \pard are "close to the English ones", while the introduction says "a Spanish excess over English of +0.33 [+0.27, +0.40] remains". Fix: "\pard lowers Spanish breaks to 0.42 per 100 words (English 0.09; unvalidated metric)".

**N7 MINOR.** "but an average that is not lower at 7B" does not say whose average. Fix: "but the 7B average of \fdv is not lower, and at 1.5B \fdv leads on IFEval".

**N8 MINOR.** l.19: add "in Spanish" and "unvalidated metric" (preregistration §3: "Every word-break number carries the label").

**N9 MINOR.** Replace "the registered tests give" with "the registered contrasts, rescored this way, give". For Vu et al., write "often answers in the wrong language", as the log quotes. Cite `wu2025fastdllmv2` for "Mask context".

**N10 MINOR (consistency).** The abstract gives "+10.0 to +15.0" (L2R); the conclusion and Limitations 4 give "+10.0 to +16.5". Fix: "with one token per step (\ltr)" in the abstract, or one range everywhere. Also state Limitations 4's rule ("the sign, not its size") in Section 6.

**N11 (open item).** On the 178 pairs where no output of Qwen, L2R or PARD reaches the cap, the extra gap is +14.6 [+6.2, +23.6] for L2R and +15.2 [+6.7, +23.6] for PARD with the standard extractor, and +9.0 [0.0, +18.0] and +11.2 [+2.8, +19.7] with the final-answer one. These are my recomputes, exploratory, on a selection that depends on the decoder.

## Consistency with neighbours

The other sections repeat +10.0 [+1.5, +18.5], +15.0, +1.5 [-2.0, +5.5], -0.5 [-6.0, +5.5], 27 and +0.47 identically; the only mismatches are N6 and N10.

## What I would move (not a finding)

The disagreement counts, the per-language sentence, the FLORES+ share and the details of the conversion sample.

Scripts: `r2_s6_gap.py`, `r2_s6_more.py` (scratchpad).
