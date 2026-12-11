# Appendix cuts: sections C to H

Read-only evaluation of `sections/10-appendix.tex` lines 589-1083 (C to H) plus
`generated/tables/tab-app-bench.tex` and `tab-app-langs.tex`, against main-text sections 00-09.
Sizes: prose words are whitespace tokens of the LaTeX source with tables removed (a `\N{}` macro
counts as one word); table size is rows x data columns. Method for "use": grep of every `\ref`
to a C-H label and of "Appendix", plus a grep of every `\N{key}` used in C-H against sections 00-09
(a key that appears in both means the main text states that number itself, so it does not depend
on the appendix for it).

Note on 00-03: these are being shortened, so references from them are flagged "(00-03)" and may
disappear. The verdicts do not rest on them except where said.

## 1. Unit-by-unit table

Abbreviations: K = KEEP, C = COMPRESS, R = MOVE TO REPOSITORY, X = CUT. "Saving" is words / table rows.

### C Results per Benchmark (prose 1,153 words, 5 tables: app-bench, trunc, preamble, extr, fpw)

**Explicit main-text references to `app:bench` or any of its tables: zero.**

| Unit | What it is, size | Use by main text | Claim needing it | Redundancy | Verdict | Saving |
|---|---|---|---|---|---|---|
| C intro | What the table holds, n per benchmark, batch, machine caveat, "Spanish below English in every row"; 161 w | none by ref | no | n, batch, machine split, IFEval exclusion all in 03-setup l.19, 27-29, 41, 53 | C to 35 w: "Table X gives the per-benchmark scores and rates behind Tables square and contrast; IFEval rates exclude the N pairs of Section 3." | 125 w |
| tab:app-bench | Score (with CI) and word breaks, 6 planners x 3 benchmarks x es/en; 18 rows x 6 cols, full width | none by ref; 04-rq1 l.42 and 06-rq3 l.9 print MGSM scores that live here and in tab:square; FLORES+/IFEval per-planner scores exist only here | yes: the pooled word-break rates of Fig. 2, tab:square and every "pooled over three benchmarks" claim of 04-05 cannot be decomposed without it | MGSM rows of the four main planners + qwen duplicate tab:square | K (the one table a reviewer looks for). Optional: drop the 6 score CIs per row to narrow it | 0 |
| Truncation para + tab:trunc | Share of top-k outputs at the cap, k=1/k=4; 67 w + 4x4 table; plus MGSM score contrast without capped pairs | none by ref; 04-rq1 l.31 reports the word-break sensitivity without capped pairs (its own numbers); 06-rq3 l.32 reports l2r/qwen truncation itself | weakly: motivates the sensitivity of 04-rq1 l.31 | the MGSM no-cap contrast (`c1.mgsm.diff.notrunc`) is used nowhere | C to one sentence with the pooled shares (k=1 and k=4, es/en: k=4 is 45.8 vs 30.0); cut table and the MGSM no-cap contrast | ~40 w, 4 rows |
| LLaDA check | Dose procedure (steps = cap vs cap/4, EOT suppressed), n, low/high rates, rises; 205 w | 03-setup l.29 and 04-rq1 l.46 give n and batch; rises and tokens per pass are rows of tab:contrast (main) | the dose definition is needed to read the LLaDA rows of tab:contrast | rates, rises, CIs, n all repeated from tab:contrast | C to ~45 w: dose definition only ("one block as long as the cap, EOT confidence suppressed, steps = cap for the low dose and cap/4 for the high"); point to tab:contrast | ~160 w |
| Preamble para + tab:preamble | Heuristic definition, validation status, shares per decoder, gap on no-preamble pairs; 163 w + 6x4 table | 06-rq3 l.64-67 states the l2r and qwen shares and cut rates and does the translation-line rescoring itself | the heuristic's definition ("a heuristic finds a preamble", 06-rq3 l.65) exists only here | the two shares the main text uses are already in 06; the no-preamble-subset gap is a second robustness check the main text does not use | C to ~50 w: definition + "checked by eye, no precision"; cut table and the no-preamble subset | ~110 w, 6 rows |
| Extractors para + tab:extr | Definitions of both extractors, disagreement counts per cell; 131 w + 5x4 table (full width) | 09-limitations l.17 "disagree on 27 of 200 English outputs of qwen" = sum of the qwen-en row (3 + 24); 03-setup l.34 (00-03) "the standard one misread the LaTeX markup" rests on the nld rows | yes: Lim. 5 and the reason for using the final-answer extractor for nld | "not checked on Spanish formats" repeated in 03-setup l.35 and Lim. 5 | C: keep both definitions (reproducibility, ~60 w); replace the table with one sentence giving qwen-en (3 std-only, 24 final-only) and the nld-AR and nld-PARD counts | ~70 w, 5 rows (a full-width table) |
| Conversion data | Sampling method and result of the langdetect check of Llama-Nemotron data; 189 w | 06-rq3 l.48 uses `convdata.es` (0) of `convdata.n` (1,600) | yes, method behind 06-rq3 l.48 | none | C to ~60 w: 8 files x 10 random byte offsets x 20 consecutive records; langdetect on first 2,000 chars; clustered, so the rule-of-three bound is rough; describes the dataset, not the unknown subset | ~130 w |
| Passes per word + tab:fpw | es/en ratio of passes per word by benchmark; relative scores k=4/k=1; 66 w + 4x3 table | **none**: no `fpw.*` or `rel.mgsm/flores.*` key appears in 00-09 | no | none | X | 66 w, 4 rows |
| Protocol | Chat template, prompt ids shared with qwen, MGSM native CoT 0-shot, FLORES cut, IFEval_es not parallel; 171 w | no ref; 03-setup l.24, 27 already state the FLORES cut and the IFEval_es list difference | the prompt format is needed to reproduce | FLORES cut and IFEval_es caveat: 03-setup l.24, 27 and Lim. 4 | C to ~60 w: template, shared prompt ids, 0-shot native CoT; keep the response-language count; cut the "reported by an agent" provenance line (R) | ~110 w |

### D Batch Size, Identity and Wall Clock (prose 798 words, 2 tables: batchid, clock)

Explicit references: **4** (03-setup l.20, l.47, l.55; 09-limitations l.28), plus 03-setup l.28 "only the batch, timing and word-rule checks of the appendix use [the pilot]". Three of the four are from 03 (00-03).

| Unit | What it is, size | Use by main text | Claim needing it | Redundancy | Verdict | Saving |
|---|---|---|---|---|---|---|
| D intro | One line; 17 w | – | – | Says it supports "the passes-versus-time remark of Section rq4"; 07-rq4 has no such remark (it is Lim. 8). Fix the pointer | C (fix) | 0 |
| Decoder vs official code | What was tested (B=1 real weights, batched loop on stub and real weights, grouping arms at k=1), what was not (top-k, grouping, L2R, PARD, qwen), keep vs drop rows, prefill/commit forwards excluded from tokens per pass; 302 w | 03-setup l.20 "reproduces the official Threshold decoder token for token, except finished rows (Appendix D)" | yes: the correctness claim of the decoder | no | C to ~120 w: one sentence per test, one on what is not covered, one on keep-vs-drop, one on the forwards left out of tokens per pass (this last one qualifies every tokens-per-pass number; keep it). Move test names/file paths to repo if any | ~180 w |
| Outputs depend on batch + tab:batchid | Token identity B=1 vs B=16 on pilot items; cache-off check; 162 w + 5x2 table | 03-setup l.55 "batch size ... also change outputs (Appendix D)" | yes, that sentence | partially 03-setup l.55 | C to ~70 w with the counts inline (e.g. "4 of 48 Spanish, ... of ... English outputs identical under Threshold; cache off and qwen also at most half"); cut table | ~90 w, 5 rows |
| Batch composition and code revision | M0 accuracy in two runs (nld exp vs ft runs), item flips, replicate 0-noise; 170 w | 07-rq4 l.61 and Lim. 6 give the 2-run difference (`ft.m0repro.dacc.es`); tab:finetune holds `ft.m0repro.acc.nemo`; 03-setup l.55 gives the replicate count | no claim needs the flip counts | largely duplicated in 07-rq4 l.61, tab:finetune, 03-setup l.55, Lim. 6 | C to ~35 w (flip counts only) or X | ~135 w |
| Wall clock pilot + tab:clock | qwen time / fdv-Threshold time at B=1, 8, 16, es/en; 147 w + 3x3 table | 09-limitations l.28 prints the B=16 values and n itself | Lim. 8 is self-contained; conditions (cache on, rows kept, one rep, L4) live only here | B=16 values in Lim. 8 | C to ~60 w: conditions + B=1 and B=16 values inline; cut the table and the citation sentence (already in background?) | ~90 w, 3 rows |

### E Grouping Rules and the Word Rule (prose 971 words, 1 table: arms)

Explicit references: **2** (05-rq2 l.13; 09-limitations l.26), plus the 03-setup l.28 mention of the word-rule check.

| Unit | What it is, size | Use by main text | Claim needing it | Redundancy | Verdict | Saving |
|---|---|---|---|---|---|---|
| Intro + The problem | 24 + 51 w | 05-rq2 l.13 | yes (definition) | – | C: merge into the word-rule paragraph | ~40 w |
| The word rule | Four join conditions; 81 w | 05-rq2 l.13 points here for how membership is read | yes: the intervention is not reproducible without it | none | K | 0 |
| How often the rule is right | Token and pair agreement, source cells, conflict-set change; 108 w | Lim. 7 prints `r3.token.es` | yes, Lim. 7 | – | C to ~45 w: token and pair agreement es/en, from 9 pilot cells; cut conflict-set sentence | ~60 w |
| The four arms | Exact procedure of OPW, NAP, random-paced, shifted; deviation of placebo; 247 w | 05-rq2 l.14-17 defines all four in one line each | the exact random-paced and placebo procedure is needed to reproduce and to judge "count-matched"/"placebo" | 05-rq2 l.14-17; the placebo deviation is also in App. A | C to ~110 w: keep the random-paced draw (seeded, among top-k's k positions) and the placebo shift (within the sub-block, group before first start); drop what 05 already says and the App. A deviation sentence | ~135 w |
| What each arm does | Prose reading of tab:arms; 155 w | 05-rq2 l.34-37 prints the same co-commit shares and the same break rates in the same order | no | **verbatim duplicate** of 05-rq2 l.35 | X, keep one sentence: "the placebo commits about as many tokens per pass as OPW (Table arms), so their difference is not pace" (this sentence is not in 05) | ~140 w |
| tab:arms | Per arm: es breaks, tokens/pass, short-step share, co-committed share, en breaks, en tokens, MGSM-es accuracy diff; 5 rows x 7 cols, full width | Fig. 3 is its graphical form; no `\ref` | yes: Fig. 3 has no numbers for tokens per pass or short steps, and "placebo and random-paced are weak doses" needs the co-commit column | co-committed column and es breaks are in 05-rq2 l.35; accuracy diffs are in Fig. 3b and 05-rq2 l.42-44 | K; optionally drop the co-committed and accuracy columns (both in 05) to make it single-column | 0 (or 2 cols) |
| Order of commits | Raw counts behind 05-rq2 l.50-56, English rates, confound, two unrun arms; 305 w | 05-rq2 l.50-56 prints the shares, both rates, the OPW counts, the confound and the Fig. 1 point; abstract/intro/conclusion cite the shares (also in 05) | only the raw k=1 counts and the English rates are not in 05 | ~80% duplicate of 05-rq2 l.50-56 | C to ~60 w: raw counts (es k=1, es OPW, en k=1) and the English in/out rates; cut the confound, Fig. 1 remark, hypothesis label and the two unrun arms (or move the unrun arms to Limitations if the author wants a refutation path stated) | ~245 w |

### F Eleven Languages (prose 476 words, 1 table: app-langs)

**Explicit references to `app:langs` or `tab:app-langs`: zero.** 07-rq4 prints almost every number this prose repeats.

| Unit | What it is, size | Use by main text | Claim needing it | Redundancy | Verdict | Saving |
|---|---|---|---|---|---|---|
| tab:app-langs | 11 languages x token cost, accuracies, diff+CI, tokens/pass (2 kinds), passes AR/PARD/ratio; 11 rows x 10 cols, full width | Fig. 4 shows only diffs and tokens/pass; 07-rq4 l.33 "higher than English's in eight of the nine others" can be checked only here (pass ratios are not in Fig. 4) | yes: 07-rq4 l.33 and l.40-44 (correlations) | Swahili/Telugu footnotes repeat 07-rq4 l.28, l.35-36 | K (it is the data of Fig. 4 and of a headline sentence). Add a `\ref` from 07-rq4 l.33 | 0 |
| F intro | Pointer, ordering, PARD/AR ratios, sources, token-cost definition, no word-break column; 143 w | – | the disclosures "English and Spanish from the first nld checkpoint, the rest from the second" and "token cost measured on all questions, pilot items included" are only here | ratio sentence = 07-rq4 l.33 | C to ~60 w: the two disclosures + "no word-break column because the detector does not apply to zh/ja/th". The pilot-included disclosure contradicts 03-setup l.28 ("held out of every result"); keep it or fix 03 | ~85 w |
| Swahili | Cap shares, tokens/pass split by cut/not cut, repeated words; 104 w | 07-rq4 l.35-36 prints the cap shares and the split | no (repeated words per 100 is the only new number, unused) | 07-rq4 + table footnote | X | 104 w |
| Telugu and Bengali | Telugu scores and no-answer counts; Bengali tokens/pass without capped outputs; 58 w | 07-rq4 l.28 prints Telugu no-answer counts | Bengali sentence answers "is Bengali's low saving a cap artefact?" which 07 never raises | Telugu: 07-rq4 + footnote | C to one sentence on Bengali (~25 w) | ~33 w |
| Japanese | CI (in 07-rq4 l.26) and cap shares with a length hypothesis; 42 w | 07-rq4 l.26 | no | CI duplicated | X | 42 w |
| Why Spanish costs more tokens but fewer AR passes | 51 w | 07-rq4 l.34 says the same in one clause | no | 07-rq4 l.34 | X | 51 w |
| Tokenizers | Multi-token word shares for three tokenizers; 78 w | 01-intro l.8 cites qwen shares from **tab:models (main)** | no | **all nine numbers are in tab:models** | X | 78 w |

### G Fine-Tuning Details (prose 1,128 words, 3 tables: progress, ftflores, ftclock)

Explicit references: **1** (07-rq4 l.67, the merged-copy sentence).

| Unit | What it is, size | Use by main text | Claim needing it | Redundancy | Verdict | Saving |
|---|---|---|---|---|---|---|
| G intro | Plan status, M0/M1/M2; 40 w | – | – | 07-rq4 l.51, 62 | C to 15 w | 25 w |
| Data | Sources, filter counts, split, token counts; 139 w | 07-rq4 l.52 summarises | reproducibility | partly 07-rq4 l.52 | C to ~90 w: keep sources, contamination screen, filter rule, split and token counts; per-reason reject counts (cap/lang/wrong) to repo | ~50 w |
| Training | LoRA rank, alpha, targets, params, steps, batch, epochs, AdamW, lr, warm-up, schedule, clip, micro-batch, max len, precisions, where the adapter is active; 108 w | none, but it is the hyperparameter list | reproducibility | none | K | 0 |
| What M1 and M2 optimize | Full loss description incl. self-speculation loss detail, active set, deviation from paper, branch weighting; 329 w | 07-rq4 l.53-55 summarises | reproducibility; the deviation from the cited loss (active set starts at frontier) should stay in the paper | 07-rq4 l.53-55 and 2 sentences repeated ("M2 differs in states and teacher"; Mix-FT citation) | C to ~160 w: M1 in one sentence; M2 branches, frontier range 1-31, loss = cited loss with CE against saved answer, temperature 3, top-k union, active set definition and the deviation; drop the KL/TV weighting detail (R: point to the training script) and the two repeated sentences | ~170 w |
| Training progress + tab:progress | Snapshot semantics; 4 snapshots x (updates, passes, tokens, dtpf M1/M2, dacc M1/M2) with CIs; 52 w + 4x7 table, full width | 07-rq4 l.60 uses only the p25 M2 tokens-per-pass gain and p25 epochs | only the p25 M2 value and its CI ([+0.62, +0.73]) | none | X the table; keep one sentence: snapshot is from the same run under one cosine schedule, after 25% of updates M2 gains x [ci] and M1 y [ci] | ~25 w, 4 rows (full width) |
| Held-out loss | Fixed-mask validation loss, divergence flag, M2-native loss fell; 85 w | 07-rq4 l.70 prints start and both end values | the "diverged" flag and "M2's own loss fell" are not in 07 and qualify l.70 | numbers duplicated | C to ~40 w | ~45 w |
| Adapter inactive in AR mode | Identity counts with adapter loaded in AR mode; 41 w | none | supports the design statement that AR mode = M0 | – | K (short, a sanity check a reviewer would ask for) | 0 |
| FLORES+ + tab:ftflores | Extracted vs first-line chrF++ for M0/M1/M2 with CIs, label-line counts; 61 w + 3x5 table, full width | 07-rq4 l.65 prints M2 extracted delta with CI and the first-line delta **without** CI | yes for the first-line CI ([+1.38, +3.90]) and the label-line counts behind "perhaps because fewer outputs open with a label line" | M2 extracted delta in 07 | C: cut table; ~50 w with M1 deltas, the M2 first-line CI and label-line counts M0/M2 inline (or add a FLORES row to tab:finetune) | ~10 w net, 3 rows (full width) |
| Wall clock + tab:ftclock | M2/M0 time at B=32 and B=1, merged vs run-time adapter, identity of merged copy, its accuracy, memory, active-rows note; 201 w + 3x3 table | 07-rq4 l.66-67 prints B=32 run-time and merged ratios and the 77-of-200 identity | conditions (L4, rows kept, two timing runs, seven batches) are only here; B=1 and memory are not used | B=32 numbers and identity in 07 | C to ~70 w: conditions, B=1 values, peak memory (10.0 / 10.2 / 15.9 GiB) inline, and the active-rows sentence (it is the strongest caveat: engine choices move the ratio as much as the adapter); cut table, merged-copy accuracy/tpf | ~130 w, 3 rows |
| Controls on confidence | Logit-scale M1 at two constants; 72 w | 07-rq4 l.71-72 prints the larger-constant numbers and the missing-M0 remark | the constant values are stated nowhere (keys suggest 1.15 and 1.3; not verified here) | 07-rq4 l.71-72 | C to ~30 w: the two constants and the smaller-constant result | ~40 w |

### H Compute (prose 209 words, 1 table: compute)

Explicit references: **zero.** 03-setup l.19 says "L4 GPUs" only. But the ACL Responsible NLP checklist asks for the compute budget (C1), and "Who ran the jobs" is, as far as I found, the paper's only disclosure that an AI coding agent launched jobs and wrote result files (no Acknowledgments or AI-use statement in 00-09).

| Unit | What it is, size | Use by main text | Claim needing it | Redundancy | Verdict | Saving |
|---|---|---|---|---|---|---|
| Intro | Hours methods differ per experiment, two adapter-hour sources, uncounted runs; 107 w | none | checklist | – | C to ~45 w: one sentence on the two counting methods, one on what is not counted; drop the session-note vs training-log hour discrepancy (R) | ~60 w |
| tab:compute | 9 rows of L4 hours | none | checklist | none | C to 5 rows: first experiment total, nld total, fine-tune data generation, fine-tune training (M1+M2), fine-tune evaluation, total (per-checkpoint hours to repo) | ~4 rows |
| Who ran the jobs | AI agent ran jobs, human approved checkpoints, scripts read numbers; 60 w | none | ACL AI-assistance disclosure | none | K (or move to an Acknowledgments/AI-use statement in the main body, where ACL expects it) | 0 |
| Software | Versions, greedy, seed 0, pinned revisions; 42 w | none | reproducibility | 03-setup l.14 "greedy" | K | 0 |

## 2. Proposed compact versions (outline and budget)

### C Results per Benchmark: ~430 words, 1 table
1. Lead (35 w): Table app-bench gives per-benchmark scores and rates behind tab:square and tab:contrast; IFEval rates exclude the N pairs (Section 3).
2. **tab:app-bench** unchanged (optionally drop score CIs).
3. Protocol (60 w): chat template, one user message, qwen gets fdv prompt ids, MGSM native CoT 0-shot, IFEval_es response-language count.
4. Extractors (90 w): both definitions; one sentence with disagreement counts for qwen-en (3 / 24) and the nld cells; not checked on Spanish formats.
5. Truncation (40 w): pooled cap shares at k=1 and k=4 in es/en.
6. Preamble heuristic (50 w): definition, checked by eye, no precision.
7. LLaDA dose (45 w): procedure only; numbers in tab:contrast.
8. Conversion-data check (60 w): sampling, clustering caveat, describes the dataset not the subset.
Cut: tab:trunc, tab:preamble, tab:extr, tab:fpw and the fpw paragraph, the no-preamble-subset gap, the MGSM no-cap contrast, LLaDA rates.

### D Decoder Checks, Batch Effects and Wall Clock: ~260 words, 0 tables
1. Decoder checks (120 w): B=1 equality with official Threshold on real weights; batched equality with rows dropped; arms at k=1 equal top-k; not covered: top-k, grouping, L2R, PARD, qwen; main runs keep finished rows; tokens per pass exclude prefill and block-commit forwards.
2. Batch dependence (70 w): identity counts inline (Threshold es/en, cache off, qwen, top-k k=1/k=4); cause not isolated; hence one batch size and canonical batches.
3. Wall-clock pilot (60 w): conditions (L4, cache on, rows kept, one repetition, pilot items) and the B=1 and B=16 ratios in es/en.
4. Batch composition (optional, 0-30 w): flip counts, else rely on 07-rq4 l.61.
Cut: tab:batchid, tab:clock, the bf16 speculation, most of the composition paragraph.

### E Grouping Rules and the Word Rule: ~340 words, 1 table
1. Word rule (110 w): candidate definition + four join conditions + masked neighbour + non-letter candidates.
2. Rule accuracy (45 w): token and pair agreement, es/en, 9 pilot cells.
3. Arm procedures (110 w): only what 05-rq2 does not say (random-paced draw; placebo shift inside the sub-block; steps may commit fewer than k).
4. **tab:arms** (keep; optionally drop the two columns already in 05) + one sentence on placebo pace.
5. Order counts (60 w): raw counts and English rates behind 05-rq2 l.50-56.
Cut: "What each arm does" prose, the confound/hypothesis restatement, the unrun arms, the conflict-set sentence.

### F Eleven Languages: ~85 words, 1 table
1. **tab:app-langs** unchanged (footnotes already carry Swahili and Telugu).
2. Disclosures (60 w): checkpoint source of en/es vs the other nine; token cost uses all questions incl. pilot; no word-break column.
3. Bengali (25 w): low tokens per pass survive without capped outputs.
Cut: Swahili, Telugu, Japanese, "why Spanish", Tokenizers paragraphs.

### G Fine-Tuning Details: ~600 words, 0 tables
1. Data (90 w). 2. Training hyperparameters (108 w, unchanged). 3. Losses (160 w, with the deviation from the cited loss). 4. Checks (130 w): AR-mode identity with adapter loaded; held-out loss and the divergence flag; 25%-snapshot sentence with CIs; logit-scale constants and both results. 5. FLORES+ (50 w): M1/M2 deltas, M2 first-line CI, label-line counts. 6. Wall clock (70 w): conditions, B=1, peak memory, active-rows caveat, merged copy not the evaluated model.
Cut: tab:progress, tab:ftflores, tab:ftclock (their used numbers go inline or into main tab:finetune).

### H Compute: ~140 words, 1 table
1. Counting methods and exclusions (45 w). 2. **tab:compute** at 6 rows. 3. Who ran the jobs (55 w). 4. Software (42 w).

### Budget check

| Section | Words now (prose) | Words proposed | Tables now | Tables proposed |
|---|---|---|---|---|
| C | 1,153 | ~430 | 5 | 1 |
| D | 798 | ~260 | 2 | 0 |
| E | 971 | ~340 | 1 | 1 |
| F | 476 | ~85 | 1 | 1 |
| G | 1,128 | ~600 | 3 | 0 |
| H | 209 | ~140 | 1 | 1 |
| **Total** | **4,735** (about 5,900 counting captions and table text, as in the brief) | **~1,855** | **13** | **4** |

Within the target (<= 2,000 words, <= 6 tables). Two table slots remain if the author wants to keep tab:extr (as a 2-row table) or add a FLORES row to tab:finetune instead of inline numbers.

### Pages saved (estimate)
- Prose: ~5,900 compiled words now (~7.4 pages at 800/page) vs ~1,900 plus captions (~2.6 pages): about 4.8 pages.
- Tables: 6 full-width (app-bench ~0.35 p, app-langs ~0.3 p, arms ~0.2 p, progress ~0.2 p, extr ~0.15 p, ftflores ~0.15 p) and 7 single-column (~0.1 p each): about 2.1 pages now. Kept: app-bench, app-langs, arms, compute (shorter): about 0.95 page. Saving about 1.2 pages.
- **Total: about 6 pages** (C-H from roughly 9.5 pages to roughly 3.5). In the PDF the deferred floats of C-H currently fill most of pages 36-39.

## 3. Ranking from least to most used by the main text

Counts are explicit references (`\ref` to the section or its tables, or "Appendix X") / main-text facts that exist only in the section.

1. **H Compute**: 0 explicit / 0 implicit. Kept only for the ACL checklist (compute, AI-use disclosure) and software versions.
2. **F Eleven Languages**: 0 explicit / 2 implicit (07-rq4 l.33 "eight of the nine" pass ratios; the data of Fig. 4). Its prose is almost entirely repeated in 07-rq4 and tab:models.
3. **C Results per Benchmark**: 0 explicit / 5 implicit (per-benchmark numbers behind pooled results; preamble heuristic for 06-rq3 l.65; conversion-data method for 06-rq3 l.48; extractor counts for Lim. 5; LaTeX-markup reason in 03-setup l.34). Add a `\ref` from 03 or 04.
4. **G Fine-Tuning Details**: 1 explicit (07-rq4 l.67) / 3 implicit (hyperparameters; p25 CI behind 07-rq4 l.60; first-line CI behind 07-rq4 l.65).
5. **E Grouping Rules**: 2 explicit (05-rq2 l.13, Lim. 7 l.26) / 2 implicit (word-rule definition; 03-setup l.28 pilot use).
6. **D Batch, Identity, Wall Clock**: 4 explicit (03-setup l.20, l.47, l.55; Lim. 8 l.28) / 1 implicit (03-setup l.28). Three of its four references are in 03, which is being shortened.

## 4. Risky cuts

1. **tab:extr to inline counts.** Lim. 5 (09 l.17) "They disagree on 27 of 200 English outputs of qwen" and 03-setup l.34 "the standard one misread the LaTeX markup" lose their support unless the qwen-en (3 + 24) and nld counts are kept in a sentence.
2. **tab:progress.** 07-rq4 l.60 "After a quarter of the updates M2 already gains 0.6x of its final" has its CI only in this table. Keep the CI inline.
3. **tab:ftflores.** 07-rq4 l.65 "the first-line score rises by ..., perhaps because fewer outputs open with a label line" has neither its CI nor the label-line counts in the main text. Keep both inline or add a FLORES row to tab:finetune.
4. **tab:batchid.** 03-setup l.55 "batch size ... also change outputs (Appendix D)" needs at least the identity counts. Cutting the cache-off row removes the only evidence that the sub-block cache is not the cause.
5. **tab:clock.** Lim. 8 keeps its B=16 numbers, but the claim that the advantage shrinks with batch size, and that Spanish reaches parity earlier, needs the B=1 values. Keep them inline.
6. **Preamble table and the no-preamble subset.** 06-rq3 l.67 "the first-line extra gap comes from preambles" then rests on the translation-line rescoring alone. The no-preamble-subset gap was a second, independent check. Cutting it weakens a claim a reviewer may push on.
7. **F intro disclosure.** "Token cost is measured on all parallel questions, pilot items included" contradicts 03-setup l.28 ("held out of every result"). Do not cut it silently: keep it, or fix 03.
8. **E "Order of commits".** Abstract, intro and conclusion cite the order shares. 05-rq2 carries them, so the cut is safe only if 05 keeps l.50-56 through the 00-03 edits. The English in/out rates ("the two languages differ within both groups") exist only here.
9. **E "What each arm does".** The sentence "the placebo commits about as many tokens per pass as OPW, so a difference between them is not pace" is not in 05. Without it the placebo contrast, the headline RQ2 intervention, is open to a pace objection. Keep that sentence and tab:arms.
10. **D decoder checks.** Compressing is fine, but the sentence that tokens per pass leave out the prefill and block-commit forwards qualifies every tokens-per-pass comparison against AR. Do not cut it.
11. **H Compute.** It has no main-text reference, but removing it fails the ACL checklist. "Who ran the jobs" is the paper's only AI-use disclosure. Compress it; do not cut it.
12. **G "Controls on confidence".** 07-rq4 l.71 says "a constant scale" and neither the main text nor the appendix gives its value. State both constants in the compressed version, or the control cannot be reproduced.

## 5. Small defects noticed (not cuts)
- D intro claims to support "the passes-versus-time remark of Section rq4"; that remark is in Limitations item 8, not in 07.
- C and F have no incoming `\ref` at all; whatever survives should be referenced from 03/04 (C) and 07-rq4 l.33 (F).
- The app-bench caption points to Section rq3 for the first-newline cut, which is defined in 03-setup l.24.
- These are my own readings of the sources, not reviewed by a human; word counts are LaTeX-source tokens, and the page estimates are approximate.
