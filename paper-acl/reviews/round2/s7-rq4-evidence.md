# Section 7 (RQ4) and Appendix "Fine-Tuning Details": evidence check, round 2

**Summary.**
1. `check.py` reports 3,986 entries and 0 problems. I recomputed 31 numbers of the section from the per-item files. All match (exploratory, not reviewed by a human).
2. Of the 16 BLOCKER/MAJOR items from round 1, 13 are closed, 3 are partly closed and none is open. All three blockers are fixed.
3. **New MAJOR item.** The ten-language correlation keeps Swahili's 2.52 tokens per pass, which outputs cut at the length cap inflate and which the section itself says not to read. With Swahili's uncut outputs, the interval excludes zero.
4. **Losses.** The description matches `losses.py`, `masks.py` and `passes.py`, and Fu et al. §3.3 (Eqs. 6–9, pp. 6–7), which I read in the PDF. That section is still missing from the reading log, and the description leaves out the active set.
5. The other new problems are minor wording issues and one inconsistency in Figure 4.

Method: three scripts in the session scratchpad (numpy, percentile bootstrap, 10,000 resamples, seed 0). They read `items.csv` of `nemo-a-mgsm`, `nemo-b-mgsm11` and `ft-es-c1-mgsm-{es,en}`, the file `train-v1.jsonl`, the training logs and the files in `speed/phase2-*`.

## Closure of round-1 items
Severity mapping: WRONG = B; OVERCLAIM, UNSUPPORTED and CITATION = M.

| # | Item | Status | Sentence showing it |
|---|---|---|---|
| 1 | 6.1 M "tokens the model wrote" (B) | closed | "7,206 examples (2.0 million tokens, 1.5 million model-written)" |
| 2 | "a quarter of the data" (B) | closed | "After a quarter of the updates (0.75 epochs)"; App. G "not runs on smaller data" |
| 3 | "English commits the most" (B) | closed | Caption: "except for Swahili … carried by outputs cut at the length cap" |
| 4 | "unchanged accuracy"; registered verdicts (M) | closed | Heading "a quality loss is not ruled out"; M2−M1 +0.0 [−5.5, +5.0] |
| 5 | Accuracy "matched", Bengali (M) | closed | "lowest lower end is −6.0 … and −10.0 in Bengali" |
| 6 | 8-language subset (M) | closed | Dropped |
| 7 | Correlation fragility (M) | partly | Intervals and Spearman added; Swahili not addressed (N1) |
| 8 | Fayyaz "similar size" (M) | closed | "+0.65 … over 20 space-delimited languages"; matches the reading log |
| 9 | "only once merged" (M) | closed | "matches the evaluated M2 on 123 of 200 outputs" |
| 10 | FLORES+ "price" (M) | closed | "we do not read its sign" |
| 11 | M2 loss and its citation (M) | partly | Text correct; §3.3 not in `group1-reading.md` |
| 12 | Two definitions of tokens per pass (M) | closed | §3: "ratio of the two sums … the mean over items" |
| 13 | M0 against the NLD Spanish cell (M) | partly | −2.0 printed, but not its cause (N5) |
| 14 | Held-out loss omitted (M) | closed | "did not fall, from 1.0942 …" |
| 15 | "registered" for a draft plan (M) | closed | "never frozen" |
| 16 | Propagation to Abstract, Intro and Conclusion (M) | closed | The claims of equality and of "recovers" are gone |

## New problems

**N1 (MAJOR).** The sentence "without it the data neither show nor exclude a relation" depends on Swahili's 2.52 tokens per pass, a value the previous paragraph says not to read. My computation (post hoc, exploratory):
- with Swahili's 90 uncut outputs (1.88), r(10) = −0.66 [−0.91, −0.06], Spearman −0.66;
- without Swahili, r(9) = −0.65 [−0.92, +0.03].

Fix: report both values. Read the result as "negative in every subset, about −0.65 unless Swahili's capped outputs are kept, wide intervals".

**N2 (MINOR, Intro).** In "a loss of Spanish quality … not ruled out", the comparison is against M1. Against M0, the interval [−4.0, +4.5] rules out a 5-point loss. Write "against the standard-loss adapter (M1)".

**N3 (MINOR).** "About as much as Spanish" overstates the match: Spanish gain minus English gain is +0.08 [+0.01, +0.16] (mine). Write "somewhat less than Spanish".

**N4 (MINOR, Fig. 4).** English is also a hollow marker, so "Swahili (hollow marker, dagger)" does not single Swahili out. Fill the English marker or write "grey hollow".

**N5 (MINOR).** "Two runs of M0 differ by −2.0", and Limitation 5 calls it "run variation". But repeat passes are identical, 200/200. The earlier run batched Spanish together with English (its last batch held 16 items, against 8) and used another code revision (`checkpoint-1/RESULT.md`). Write "runs that differ in batch composition and code revision".

**N6 (MINOR, App. G).** "The 6.1 million tokens of Section 7" points to a number that Section 7 no longer prints. Write "of Table 24".

**N7 (MINOR, App. G).** Add that the PARD-branch loss covers only the slots from the frontier up to the student's first argmax error (`losses.py` `active_set`; Fu's "accepted + 1"). Add §3.3 to the reading log.

**N8 (MINOR).** The main text gives only the merged 0.86. Add "(1.24 with the adapter applied at run time)".

**N9 (MINOR).** "−1.0 points from M2 [−6.0, +4.0]": write "accuracy −1.0 [−6.0, +4.0] points against M2".

**N10 (MINOR).** "Nine of the ten other languages" counts Telugu, which the section drops; without it the count is eight of nine. The same wording is in the Intro and the Conclusion.

**N11 (MINOR).** The pooled +0.68 is exploratory in the registry, and the text gives no inline label.

## Numbers recomputed (all OK)

**NLD accuracy:**
- range −3.0 to +6.0;
- Japanese +6.0 [+1.0, +11.0];
- lowest lower ends −6.0 (Russian) and −10.0 (Bengali);
- pooled over ten languages +0.5 [−1.15, +2.20];
- Telugu 2.5 / 3.0 %, with 109 / 120 outputs without an extracted answer;
- Swahili AR 10.5 %, outputs at the cap 61.5 / 55.0 %.

**NLD tokens, passes and correlations:**
- pooled tokens per pass 2.33 / 2.25 / 1.52;
- AR passes 241 / 298;
- pass ratios 0.42 / 0.45 / 0.70, and Swahili 0.418 against English 0.419;
- tokens per pass 2.43 / 2.29 / 1.51, and Swahili 2.52 [2.38, 2.67];
- Swahili cut / uncut: 3.04 / 1.88 tokens per pass, 13.0 / 0.3 duplicates per 100 words;
- r = −0.66 [−0.90, −0.09] (eleven languages) and −0.44 [−0.84, +0.26] (ten), Spearman −0.51 / −0.35.

**Fine-tune:**
- data: 11,587 prompts, 7,206 examples, 2,044,040 tokens, of which 1,529,459 are answers;
- tokens per pass 2.27 / 2.74 / 3.08; M2 − M0 +0.81 [+0.74, +0.88]; pooled +0.68 [+0.60, +0.75];
- accuracy +0.5 [−4.0, +4.5]; the two M0 runs differ by −2.0;
- M2 − M1: +0.34 [+0.28, +0.40] tokens per pass and +0.0 [−5.5, +5.0] points;
- English: accuracy −2.0 [−6.0, +2.0], tokens per pass +0.72 [+0.66, +0.79];
- after a quarter of the updates: 0.75 epochs, +0.68;
- word breaks −0.05 [−0.14, +0.04];
- FLORES+: tokens per pass +0.15, chrF++ −0.59 and +2.61; 787 of 962 outputs open with a label line;
- wall clock: merged 0.86; 123 of 200 outputs identical, and the unmerged timing run matches the evaluated M2 200/200 (`reference_run.csv`); peak memory 15.9 / 10.0 GiB;
- held-out loss 1.0942 / 1.0996 / 1.1062;
- confidence scale (logits × 1.3): 3.16 tokens per pass, −1.0 [−6.0, +4.0] points.

## Consistency with neighbours
- Intro, Conclusion, Limitation 11 and §3 agree with Section 7.
- Exceptions: N2, N5 and N10.

## If something must move
- FLORES+ and wall-clock sentences → App. G.
- Spearman values and the Fayyaz sentence → App. F.
