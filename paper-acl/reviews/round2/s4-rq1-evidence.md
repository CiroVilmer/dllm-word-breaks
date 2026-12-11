# Section 4 (RQ1): evidence check, round 2

**Summary (5 lines)**
1. All 17 substantive round-1 items are closed. `python analysis/check.py` passes: 3,986 entries, 0 problems.
2. I recomputed every headline number from the per-item files with my own code and draws (10,000 resamples). All match, to bootstrap noise in the interval ends.
3. One BLOCKER, a self-contradiction: Section 4 calls the preregistration "frozen", but Appendix A says "We cannot show a frozen version".
4. Two MAJOR items. The k = 1 per-checked "excess" has an interval that reaches one (1.33 [0.99, 1.92], computable from the stored word rows). The registration clause names only the pooling, not the metric change or the change of decision rule.
5. Minor items: the Threshold contrast is IFEval-driven; the sensitivity subsets need their n; Fig. 2b is never cited. "Rise" and "contrast" are mixed up across sections.

## Recomputed (own script; per-item `items.csv`; per-word rows for per-checked)

| Quantity | Paper | Mine |
|---|---|---|
| WB/100 k1, k4 (es; en) | 2.36, 10.57; 0.14, 0.61 | 2.358, 10.570; 0.142, 0.607 |
| Contrast pooled; SE | +7.75 [+6.50, +9.04]; 0.653 | +7.748 [+6.49, +9.07]; 0.653 |
| Per benchmark | +6.26 / +7.61 / +7.82 | +6.257 / +7.610 / +7.821 |
| Relative rise es, en, ratio | 4.48, 4.28, 1.05 [0.64, 1.67] | 4.483, 4.282, 1.047 [0.63, 1.66] |
| Threshold contrast | +0.16 [-0.20, +0.49] | +0.164 [-0.19, +0.50] |
| Loop-free; untruncated | +10.43 [+8.42, +12.50]; +7.47 [+6.88, +8.07] | +10.43 [+8.49, +12.55] (998); +7.47 [+6.89, +8.10] (670) |
| Loops; cap at k4 | 28.3/16.7; 45.8/30.0 | 28.25/16.75; 45.85/30.03 |
| C1 MGSM; FLORES+; IFEval | -14.5 [-25.0, -3.5]; -6.49 [-7.69, -5.28]; +2.4 [-3.9, +8.8] | -14.5 [-25.0, -4.0]; -6.489 [-7.68, -5.29]; +2.44 [-3.87, +8.55] |
| Per-word ratio k4; per-multi k4, k1 | 17.4 [12.9, 24.7]; 2.2 [1.7, 3.1]; 2.3 [1.6, 3.4] | 17.43 [12.8, 24.3]; 2.24 [1.66, 3.10]; 2.27 [1.63, 3.36] |
| Exposure k4; checked share | 23.1/3.0; 88.0/55.5 | 23.09/2.97; 88.0/55.5 |
| Per-checked k4, k1, thr | 1.42, 1.33, 1.32 (no CI) | 1.42 [1.07, 1.94], 1.33 [0.99, 1.92], 1.32 [0.97, 1.90] |
| Per-checked L2R, PARD | 0.32 [0.19, 0.63], 0.44 [0.29, 0.72] | 0.323 [0.20, 0.62], 0.439 [0.29, 0.73] |
| Not co-committed share k4 | 17.8 / 21.7 | 4255/23958, 358/1647 |
| tpf k4, thr; Qwen floor; LLaDA, NLD rows | 3.53/3.52, 1.59/1.64; 0.17/0.24; +2.02, +4.30, +1.44 | 3.530/3.525, 1.587/1.642; 0.166/0.245; +2.020, +4.298, +1.436 |

## Round-1 items

| Round-1 item (row) | Status | Sentence |
|---|---|---|
| "Preregistered", "only first row registered", LLaDA "no test planned" (3, 14, 17) | Closed | l.24 "had set the contrast per benchmark ... pooled it"; caption "had also set the two LLaDA rows" |
| "No" unreachable (5) | Closed | l.23 "No was out of reach" |
| Two-level rule (8) | Closed | l.9 |
| "Survives its test" (10) | Closed | l.24 "makes the label exploratory" |
| Scores "not preregistered" (25) | Closed | l.68 |
| "MGSM only" (26, 27) | Closed | heading; l.70 |
| IFEval "do not differ" (24) | Closed | l.71 "we detect no difference" |
| Sign of -14.5 (23) | Closed | l.69 |
| "Pays in passes", "widens it", dual hypothesis (31, 34, 35) | Closed (deleted) | see N7 |
| k = 1 shares beside k = 4 (37) | Closed | l.80 |
| 4,000 resamples (38) | Closed | registry now 10,000; reproduced |
| Fragility already at k = 1 (39) | Closed | l.81 |
| "Upper bound" (41) | Closed | removed; l.82 |
| "Disappears" (42) | Closed | l.85 |
| "Model matters" (21) | Closed | l.75 |
| Fig. 2 bars; k = 8 (fig.) | Closed | caption; l.64 |
| LLaDA batch; extractor (16, 22) | Closed | l.74; l.69 |

## New problems

**N1 BLOCKER (self-contradiction).** "the frozen preregistration" (l.24, l.68, Table 3 caption; also S3 l.80) against App. A, item Approval: "We cannot show a frozen version of the first experiment's file". Also against Table `tab:prereg`: header "draft", approval line left blank. Fix: "the preregistration approved on 2 November".

**N2 MAJOR.** l.83-84: "without intervals. ... an excess of similar size per checked word is already there at one token per step." The cp1 word rows exist in the analysis root, `dllm-planners-analysis/results/cp1-main-*/metrics/broken_words@2/`, so the "no per-word rows" docstring of `register_checked` is out of date. My paired, stratified bootstrap reproduces every point value, and its break counts equal `items.csv`. It gives 1.42 [1.07, 1.94] at k = 4, 1.33 [0.99, 1.92] at k = 1 and 1.32 [0.97, 1.90] under Threshold. Fix: register these intervals and write: "... at k = 4 the excess per checked word is detectable; at k = 1 and under Threshold its interval reaches one." Give S5 l.52 the same interval for 1.32.

**N3 MAJOR.** l.24 names only the pooling. App. A records two more changes to this contrast before the main runs: the Holm family was replaced by this interval rule, and the all-subtype metric by non-words plus splices, chosen after an audit of the pilot outputs. Under the registered metric the contrast is +13.92 [+9.24, +18.53] over 1,653 pairs. Fix: "...; the checkpoint plan pooled it, replaced the Holm-corrected tests with this interval rule and, after the pilot, the all-subtype metric with non-words plus splices, all before the main runs (Appendix A)."

**N4 MINOR.** l.65: IFEval holds 73% of the k = 1 words, so it drives the pooled +0.16. Per benchmark (`t37thr.*`, recomputed), MGSM is +0.20 [+0.02, +0.38], FLORES+ +0.43 [+0.33, +0.54] and IFEval +0.12 [-0.36, +0.56]. Add: "inside the margin on every benchmark, though above zero on MGSM and FLORES+".

**N5 MINOR.** l.64: add n, 998 and 670 of 1,625 pairs. The untruncated set keeps only 67 of the 463 IFEval pairs.

**N6 MINOR.** l.84 "Most of the factor is therefore exposure": the factor decomposes as 17.4 ≈ 7.8 (exposure) × 1.6 (detector coverage, 88.0/55.5) × 1.42 (per checked word). Name the coverage factor in the text.

**N7 MINOR.** Fig. 2(b) is never cited. Cite it at l.69. Its Threshold diamonds (es 61.5→52.0, en 76.5→73.0, at 1.71 against 2.44 tokens per pass) need one caption clause.

**N8 MINOR.** l.85: the L2R and PARD ratios come from the second machine (App. A, item Machines). Add "(second machine; Section 5)".

**N9 MINOR.** l.5 asks about the level, but the test is a difference of rises. Rewrite: "whether committing more tokens per step malforms more Spanish than English words".

## Consistency with the other sections

- Same value and wording in every section that uses them: 2.36/0.14, +7.75 [+6.50, +9.04], 0.17/0.24, 45.8/30.0, 28.3/16.7, 12.0, and +0.16 [-0.20, +0.49] (only its name differs, see below).
- The conclusion and Limitations item 2 call +0.16 "the rise", but it is the contrast (Section 4 and the introduction say "contrast").
- The abstract gives +7.75 without "exploratory" and "a similar factor" without its interval [0.64, 1.67].
