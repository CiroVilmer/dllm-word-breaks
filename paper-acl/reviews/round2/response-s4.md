# Response, Section 4 (RQ1), round 2

File: `sections/04-rq1.tex`. Words (`keys_used.py`): 1,078 before, 1,077 after. `keys_used.py --values` reports no missing key and no TODO key. No literal results were typed. No human has reviewed this revision.

## Per review item

### ARR reviewer (`s4-rq1-arr.md`)

| Item | Status | How |
|---|---|---|
| N1 MAJOR, ratios against the English false-alarm level | Done | Opening paragraph says the English rate at k = 1 does not exceed the AR level (`wb.pooled.k1.en` against `wb.pooled.qwen.en`) and that a difference of rises cancels that floor. The fragility paragraph reads fragility only at k = 4 and gives `c2.pooled.k1.en.permulti` against `c2.pooled.qwen.en.permulti`. "An excess of similar size per checked word is already there at one token per step" is deleted. The reviewer's "net of AR levels, about 2.7" is hand arithmetic with no key: not used. |
| N2 MAJOR, k = 8 secondary | Done | One sentence with `t37k8.pooled.*` and `loop.pooled.k8.*`; read as no result about word form. The reason ("repeats enter the denominator") is not stated, since no log supports it. |
| N3 MAJOR, Figure 2(b) never cited | Done | Scores paragraph cites Figure 2b with `score.mgsm.k1.*`, `score.mgsm.thr.*` and `sq.parconf.diff` (exploratory). The sentence "keeps word form near k = 1; we cannot say it keeps the accuracy gap" follows. |
| N4 MINOR, decomposition implicit | Done | Product of three ratios named: exposure, detector coverage (checked share, `c2.checked.share.k4.*`), per checked word (`c2.pooled.k4.ratio.perchecked`, no registered interval). The factors are not multiplied out, because no key holds the exposure ratio. |
| N5 MINOR, Threshold at a smaller dose | Done | Probe paragraph: Threshold commits fewer tokens per pass than k = 2 (`tpf.pooled.k2.es`, `wb.pooled.k2.*`) and less than half of k = 4. MGSM tokens per pass under Threshold (`tpf.mgsm.thr.*`) are in the Figure 2 caption. |
| N6 MINOR, consistency | Partly | Within Section 4, +0.16 is now "the same difference" of the two rises, as in the opening. The other sections (introduction, conclusion, Limitations, Section 5 l.103 and l.117, Section 3 l.9) are not mine: see "Open for the human author". |
| N7 MINOR, readability, registration bookkeeping | Done | "Two facts" is split into a result paragraph and a "Test and registration" paragraph. Registration bookkeeping is now in one place, as one sentence of history. Section 3 repeats the rule and the standard error: needs the Section 3 author to cut. |
| N8 MINOR, small additions | Partly | Pair counts (`t37noloop.pooled.pairs`, `t37notrunc.pooled.pairs`) and the English k = 2 rate (`wb.pooled.k2.en`) added. Not done: the note that the Spanish Threshold interval is hidden by its marker; I have not inspected the figure (see requests). |
| Move or cut | Done | The k = 1 per-multi ratio and the per-checked ratios at k = 1 and under Threshold left the text. The L2R and PARD per-checked sentence was cut (Section 5 l.52 has it). The pooling clause stays, merged into the history sentence. |

### Evidence reviewer (`s4-rq1-evidence.md`)

| Item | Status | How |
|---|---|---|
| N1 BLOCKER, "frozen preregistration" | Done | Now "the preregistration approved on 2 November" (twice in the text); the Table 3 caption is generated, see requests. |
| N2 MAJOR, k = 1 per-checked "excess" | Done | The sentence is deleted and no per-checked ratio at k = 1 or under Threshold is stated. The evidence reviewer's intervals (1.42 [1.07, 1.94], 1.33 [0.99, 1.92], 1.32 [0.97, 1.90]) are not registered: I did not use them. See "Table and figure requests". |
| N3 MAJOR, what changed since the preregistration | Done | One sentence: per benchmark, Holm-corrected tests, all-subtype metric; the checkpoint plan pooled it, replaced the tests with the interval rule and, after the pilot, changed the metric to non-words plus splices. `t37all.pooled.*` gives +13.92 over 1,653 pairs. |
| N4 MINOR, Threshold contrast IFEval-driven | Not done | Per-benchmark values exist (`t37thr.mgsm.ci`, `t37thr.flores.ci`, above zero) but I cut them for length. The text keeps "exploratory" and the unmatched-dose caveat. |
| N5 MINOR, n of the sensitivities | Done | 998 and 670 of 1,625. The 67 of 463 IFEval pairs in the untruncated set is not stated (no key found). |
| N6 MINOR, coverage factor | Done | See ARR N4. |
| N7 MINOR, cite Figure 2b, caption clause | Done | Cited in the scores paragraph; the caption gives MGSM tokens per pass under Threshold. |
| N8 MINOR, L2R and PARD ratios from the second machine | Done by deletion | The sentence is gone; Section 5 should carry the machine remark. |
| N9 MINOR, l.5 asks about the level | Done | The question is carried by the heading and the result paragraph (the difference of rises). No separate "Question" sentence remains, for length. |

### Newcomer reviewer (`s4-rq1-newcomer.md`)

| Item | Status | How |
|---|---|---|
| N1 MAJOR, Threshold without a parallelism caveat | Done | Threshold: 1.59 / 1.64 tokens per pass; k = 2: 1.87 with 8.66 Spanish breaks; reading "stays near its k = 1 level, not that parallelism of the size of k = 2 is harmless". I did not write the reviewer's "tokens per pass alone do not set the rate": the decoders differ. |
| N2 MAJOR, fragility mixes in coverage | Done | See ARR N4. |
| N3 MINOR, registration told five times | Partly | One history sentence in Section 4, none in the figure caption. Section 3 and Table 3 caption not mine. |
| N4 MINOR, readings after sensitivities | Partly | "so it does not rest on them" was cut for length; the pair counts are given. The reading "most of the Spanish rise happens by k = 2" is in the Figure 2 caption. |
| N5 MINOR, dangling pointer to Section 4 forward passes | Done | MGSM tokens per pass 1.71 and 2.44 in the Figure 2 caption. The Section 5 pointer (l.117) is for its author. |
| N6 MINOR, "below one" without caveat | Done | L2R and PARD sentence removed. |
| N7 MINOR, +0.16 named three ways | Partly | See ARR N6. |
| N8 MINOR, 8.66 against 8.83 | Not done | The text says "the rates" at k = 2 under the pooled definition used in the section; "pooled over three benchmarks" is not repeated. The Figure 2 caption says "pooled over three benchmarks". |
| N9 MINOR, Figure 2 caption | Done | Reading of (a) and (b); why x is below k (tokens before the end-of-text token only, a pass may commit fewer than k: Section 3 l.45 and the Appendix "Short" column support the two parts, no single measurement says which one lowers the value from 4 to 3.53). |
| N10 MINOR, wording | Partly | Done: bias sentence reworded; "the adaptive rule of Fast-dLLM v2"; "for NLD-3B we compare" kept in compressed form; "descriptive checks". Not done: "Spanish already breaks" kept as in the proposed opening heading. |

### Guide and task items

| Item | Status |
|---|---|
| "Frozen preregistration" removed | Done |
| Pre-registration to checkpoint-plan change (pooling, rule, metric; `t37all.pooled.*`) | Done |
| Open with the result | Done; the heading and first sentences follow the newcomer proposal. |
| Why a break can happen at one token per step (pointer to Section 5, order) | Done; marked as a hypothesis. |
| Threshold contrast with caveat, k = 2 as the comparable point | Done |
| English rate at the false-alarm level; per-multi comparison | Done |
| Decomposition only with registered values | Done as a product of named ratios; no multiplied-out numbers |
| k = 8 in one sentence | Done |
| Figure 2b cited with `score.mgsm.thr.*` | Done |
| Figure 2 caption: what to read, why x is below k | Done |

## Cut

- "We first ask ..." question paragraph (the heading and the result paragraph carry it).
- Loop and length-cap percentages at k = 4 (`loop.pooled.k4.*`, `trunc.pooled.k4.*`) and Spanish MGSM accuracy at k = 4 (`score.mgsm.k4.es`).
- Per-multi ratio at k = 1, per-checked ratios at k = 1 and under Threshold, L2R and PARD per-checked sentence.
- "The contrast does not isolate joint commits" sentence with `mech.k4.*.notco.share`.
- Threshold English rate and the Threshold tokens-per-pass sentence for English only (kept in the caption for MGSM).
- Design constant of the \fdv window and LLaDA/NLD sentences (merged into one).

## Table and figure requests

1. Table 3 (`tab-contrast`) caption: replace "frozen preregistration" with "the preregistration approved on 2 November" (generator not edited).
2. Register intervals for the per-checked ratios at k = 4, k = 1 and under Threshold (the evidence reviewer reproduced them from `results/cp1-main-*/metrics/broken_words@2/`: 1.42 [1.07, 1.94], 1.33 [0.99, 1.92], 1.32 [0.97, 1.90]); if the k = 1 interval reaches one, Section 4 may then say that the k = 4 excess per checked word is detectable and the k = 1 one is not. Also register the ratio of exposure shares and the coverage ratio, so the text can multiply the three factors.
3. Figure 2: check whether the Spanish Threshold interval in (a) is hidden by its marker (ARR N8); if so, say it in the caption. Check that "most of it by k = 2" and "stays below one" match the plotted points (they match the keys: 8.66 of 10.57; English 0.61 at k = 4).
4. Figure 2 caption claim "x value is below k because ..." needs a human check against the decode loop.
5. Table 3 floats to page 8, inside Section 5 (newcomer N10): place it with `[t]` earlier or after the first paragraph of Section 4.

## For the appendix

- Per-multi-token ratio at k = 1 (`c2.pooled.k1.ratio.permulti`) and the per-checked ratios at k = 1 and Threshold, with their intervals once registered (Appendix B).
- The k = 4 loop and length-cap shares and Spanish MGSM accuracy at k = 4 (Table of truncation already in the appendix).
- IFEval's weight in the Threshold contrast: per-benchmark values `t37thr.mgsm.*`, `t37thr.flores.*`, `t37thr.ifeval.*`.

## TODO keys

None.

## Open for the human author

- Contradictions with other sections that I cannot edit: +0.16 is "the contrast", "the rise" or "the same contrast" in the introduction, conclusion and Limitations 2: use "the difference of the two rises from k = 1 to Threshold". Section 5 l.103 drops "in absolute terms"; Section 5 l.117 points to a language gap in forward passes in Section 4 that this section only reports as MGSM tokens per pass under Threshold. Section 3 l.9 says LLaDA "checks that the effect is not specific to one model"; this section says "not replications". Section 3 repeats the rule, the standard error and "No was out of reach".
- The abstract gives +7.75 without "exploratory" and "a similar factor" without its interval; the abstract and conclusion disagree on the range ("+10.0 to +15.0" against "+10.0 to +16.5").
- Under "register": whether to register the per-checked intervals (request 2) before submission.
- The sentence on Threshold (+0.16, inside the margin) rests on Threshold committing fewer tokens per pass than k = 2. A matched-dose contrast (Threshold against a k that commits the same tokens per pass) would need a run or a stratified analysis; none exists.
- The sentence "most of the factor is exposure" now relies on the per-multi ratio 2.2 [1.7, 3.1] against 17.4; the exposure ratio itself has no key.
