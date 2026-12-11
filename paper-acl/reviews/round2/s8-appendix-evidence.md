# Round 2, evidence check: Conclusion (§8), Limitations, Appendix

Summary:
1. `python analysis/check.py`: 3,986 entries, 0 problems. I traced 60+ appendix numbers to their sources and recomputed six from `items.csv` (list at the end). All match.
2. Round 1: 19 of 20 items are closed and 1 is partly closed. Appendix A now matches the registration files; Appendix B matches `broken_words_v2.py`.
3. New BLOCKER: Appendix B gives the wrong reason for "sancada" and calls this real Figure 1 output "constructed". Appendix A also has four small factual slips.
4. New MAJOR: the 85.5 against 83.5 batch-composition example is confounded with a code revision. The "exploratory" label contradicts the released `table37.csv`, and the text does not say so.
5. The appendix holds nothing that identifies the authors. One range (+15.0 against +16.5) differs between the abstract and the Conclusion.

Status: verdicts from the files at `b445842` and the main checkout's results. No human has reviewed this review.

## Closure of round-1 items

| # | Item | Status | Sentence that shows it |
|---|---|---|---|
| 1 | "passes a registered test" | closed | "fixed before the main runs and exploratory until the detector is validated" |
| 2 | Mechanism stated as fact | closed | "(we read this as pieces committed out of order, a hypothesis)" |
| 3 | "removes both mechanisms" | closed | "0.42 (PARD) and 0.21 (L2R) ... against 0.17" |
| 4 | "decoder is not where the gap comes from", "sits in the model" | closed | "PARD adds +1.5 [-2.0, +5.5], so most of the gap is not a cost of parallel commits" |
| 5 | "joint training did not" | closed | "with the weights fixed ... -0.5 [-6.0, +5.5]" |
| 6 | Saving "shrinks with token cost" | closed | "In nine of the ten other languages ..." (m2) |
| 7 | "recovers part of it" | closed | removed |
| 8 | Limitations: extractor, machines, families, fine-tune, deviations | closed | L4 "27 of 200"; L6; L10; L11; L12 |
| 9 | App A registered scope | closed | Table prereg: "family of five with Holm correction" |
| 10 | "We did not register" scores and grouping | closed | Dev. 4–5; Table status |
| 11 | Fine-tune "registered" | closed | Dev. 18 "never frozen"; verdicts reported |
| 12 | Nine missing deviations | closed | Dev. 1, 3, 5, 9–12, 15 |
| 13 | cp4 tests; "before the frontier runs" | closed | Table cp4 (12 cells match `scores.md`, `word_breaks.csv`); dev. 16 |
| 14 | App B definitions | closed | Matches `broken_words_v2.py`, `words.py`, `hunspell.py` (22 `es_*`, `PREFIX_ZIPF` 3.0, allowlists, precedence) |
| 15 | Preamble check | closed | "checked it by eye on a few items" |
| 16 | "shrinks sooner in Spanish" | closed | "Both ratios fall by a similar factor." |
| 17 | Batch cells; batch size | closed | Table batchid (see M1) |
| 18 | 6.1 M tokens; "quarter of the data" | closed | "2,044,040 tokens"; "three quarters of the data once" (m8) |
| 19 | M2 loss | partly | Teacher, temperature 3 and top-200 are stated; the active set is missing (m9) |
| 20 | Missing compute | closed | Table compute "1.74" |

## New problems

### BLOCKER

**B1. Appendix B, the "sancada" example.** The text: "``sancada'' of Figure~\ref{fig:example} is a non-word, because ``sancionada'' explains both of its ends. Both examples are constructed ...; we have not drawn a real splice from the outputs."
- "sancada" is a real output: top-k k = 4 on `flores-es-0265` (`generated/fig1_example.json`).
- "sancionada" appears only in the L2R output of that item. The one-word rule reads words of the same output only.
- The stored row (`results/nemo-a-flores/metrics/broken_words@2/...-k4-b32-s0.jsonl`) labels it `non_word` with no splice donor: no other word of that output ends in "ada".
- Real splices are stored, for example "semra" = "sem" + "ra", donor "maestra" (`results/cp3-dllm-mgsm/metrics/broken_words@2/`, one-per-word k = 4, mgsm-es-0017).

Fix: "``sancada'' (Figure 1, a real output) is a non-word: no other word of its output ends in ``ada'', so it cannot be a splice. ``bookstion'' is constructed." Then add one real splice.

**B2. Four factual slips in Appendix A.**
- (a) Table prereg, row "Gap runs": "five more languages ... a threshold sweep for M0" is wrong.
  - The plan has five languages in all (es, en, de, fr, ru), three of them new, on two models.
  - Its sweep covers M0, M1 and M2, plus M0 at τ 0.6 and 0.55 (`paper_gaps/preregistration.md` §3.1, §4).
- (b) Dev. 18: "the threshold sweep for M0 is not run". The registered sweep is of M0, M1 and M2 (`ft_es_experiment/preregistration.md:50`).
- (c) Dev. 19: "two later plans are marked draft". There are three: cp4, fine-tune and gap runs. "Not reviewed by a second person" also understates the fine-tune and gap plans: both record that no human reviewed them.
- (d) Dev. 19: "We cannot show a frozen version". The file has two commits, both on 2 November (473cd5a, 12837fa), and none after. Write: "unchanged since 2 November, but the approval line records no version identifier."

### MAJOR

**M1. App C, "Batch size, not batch composition", and Limitation 5.** The 85.5 against 83.5 difference is presented as a batch-composition effect.
- The two runs also differ in code revision. The `ft.m0repro.*` registry note says they "differ in code revision (git_sha) and spec only".
- The gap plan (§3.5) says "a token difference cannot be attributed to the batch composition alone".
- L5 calls them "two runs of one NLD configuration".

Fix (App C): "... with another batch composition and another code revision; we cannot say which moved the 8 items". Fix (L5): "two runs that differ in batch composition and code revision".

**M2. App A: "The code applies the plan ... Both documents then make the contrast ... exploratory."**
- The checkpoint plan marks the label exploratory only on "failed validation" once labels exist (`prompt-final.md:129-131`).
- The released `checkpoint-1/tables/table37.csv` pooled row reads `exploratory = false`, `unvalidated`.

Fix: "Under the checkpoint plan the status is 'unvalidated' and the released table does not mark the label exploratory; we apply the stricter precondition of the preregistration."

### MINOR

- **m1** Conclusion: "-4.73 ... against a placebo" has no interval or status. Add [-5.98, -3.55] and "at k = 2, post hoc".
- **m2** Conclusion: "nine of the ten" counts Telugu and rests on point values (0.45 against 0.42). Add "(point values; eight of nine without Telugu)".
- **m3** Consistency: the abstract and introduction give "+10.0 to +15.0", while the Conclusion and L4 give "+10.0 to +16.5". Use one range and add "on MGSM".
- **m4** Table k28 caption: "Spanish rises less than English at k = 8" holds pooled and on IFEval only. MGSM (+2.93) and FLORES+ (+2.37) are positive.
- **m5** App A: "not relevant against its threshold". Word breaks have no relevance threshold (cp4 §5).
- **m6** Dev. 17: the gate statistic itself gave skip: es −1.0 [−2.5, 0.0], en 0.0 [−1.5, +1.5] (`L2R_DECISION.md`). Humans applying it was the registered procedure. State the values.
- **m7** App C, pilot batch check: these are all-subtype rates, duplicates included. The MGSM-only contrast moved from 13.2 (B = 1) to 9.6 (B = 16), with no interval (`checkpoint-0/RESULT.md`). Give both.
- **m8** App G: "The 6.1 million tokens of Section~\ref{sec:rq4}" is stale, because §7 now says 2.0 million. Point to Table progress.
- **m9** App G: add that the PARD-branch loss covers only positions from the frontier to the student's first argmax error (`losses.py`, `active_set`).
- **m10** Citations: the reading log for `fu2026nemotron` lacks §3.3, where the loss is. Mix-FT trains "with no teacher", so "follows" is too strong: write "shares the idea of".
- **m11** App C, Protocol: the IFEval_es counts (64/541, 18/31) come from a line that `spec.md:832` labels "[reported by agent ... unverified]", yet the registry marks them measured.
- **m12** L9: "the only wall-clock pilot" overlooks the fine-tune timings. Use App C's wording, "the only wall-clock comparison with an AR model".
- **m13** Dev. 1: the letter-run words (8 Nov) came before the pilot ended, not "with it". Table status: "Reported, not tested; not registered" mixes the square with PARD against Threshold. Split the row.

## Numbers checked (all match)

- Recomputed from `items.csv`: arm k = 4 rates 10.61, 0.59, 3.44, 0.18, 7.86, 0.57.
- Table k28: all 8 cells. Zipf 2.0: +8.12 [6.84, 9.43]. Table cp4: all 12 cells. IFEval decomposition: [-0.41, 11.81].
- Held-out loss: 1.0942, 1.0996, 1.1062; native loss 1.437 → 1.297.
- Training-loop hours: 4.13, 4.16.
- Filter: 3,984 = 2,191 + 1,266 + 527 (2,079 from Bactrian-X). Data: 7,603 = 7,206 + 397; 11,587.
- Manifest: lr 5e-5, warm-up 21, maximum length 1,024, r 32, α 64, 49,414,144 parameters, 256 validation examples, top-200, checkpoints 169/338/507/676, 3.0019 passes.
- Batch identity: 4, 14, 8, 16, 24, 19 of 48; 16 and 8 of 100. Replicate: 400 of 400.
- LLaDA: +2.02, +4.30. NLD pass ratios (Swahili 0.4175 against English 0.4195). Compute total: 79.05.

## Anonymity

The appendix names no person, path, VM or hash; it uses only "the first author" and "the authors". The registry notes say "Ciro's VM" and "Franco's VM", so they must not ship in an anonymous supplement.

## What I would move

Table checked, Table fpw and the order counts could go to supplementary material.
