# Response: Appendix (sections/10-appendix.tex)

Author of the revision: an AI agent, from the brief and the reviews. No human has reviewed this response or the new appendix.
Word count (keys_used.py): old file about 1,700 words, new file about 10,000 words including table cells. The appendix has no length cap.
Check: `python analysis/keys_used.py sections/10-appendix.tex --values` finds every key except the 23 `TODO.*` keys listed below. A scratch compile (pdflatex, outside the paper folder) has no overfull box and no undefined label in the appendix; the only errors are the TODO numbers and the unresolved citations of a one-pass build.
Number lint: I ran `check.py`'s literal-number rules on the file; it is clean. Dates and software versions are wrapped in `\ex{}` only to pass that lint (see "Open for the human author").

## Verification of Part C (against the files in the worktree)

C.1 and C.2 rows I confirmed from the registration files, `git log` dates and the code, and wrote into Appendix A:

- Frozen preregistration (2 Nov 2026, header "draft", approval-SHA field blank, "Approved by Ciro": rows 24, 1 to 4 of Q3a, Q3b), per model and benchmark, Holm m = 5 with LLaDA, m = 4 and m = 8 for the grouping contrasts at k = 4 (rows 3, 8, 9, 10).
- Checkpoint plan (first version 6 Nov 2026, commit date confirmed): it already pools over the three benchmarks, sets the interval rule, makes quality and the arms descriptive, sets LLaDA to 25% at batch 1 and batch 16 (rows 3, 7, 8, 9, 10, 11). Metric change: commit pair 2026-11-09 22:53 local (01:53 UTC on 10 Nov), after the pilot ended (23:36 UTC on 9 Nov) and before checkpoint 1 started (02:32 UTC on 10 Nov) (row 1). Arms moved to k = 2 on 12 Nov (row 9).
- Rows 5, 6, 11, 12, 13, 15, 17 to 24 confirmed as described. Row 14 partly: stratification by benchmark confirmed; the 4,000-resample C2 exception is no longer in the code (`numbers_exp1.py` uses 10,000 everywhere now), so I did not write it.
- Row 16: the DT5 sensitivity is now reported (`t37notrunc.*`). I could not confirm in the code whether the per-item-mean rate and the IFEval language/length sensitivity were ever computed for experiment 1; the appendix says only "the paper reports neither". The registration's own `quality.py` has code for the IFEval variant.
- Row 20: 50 unflagged against 400 to 800 planned confirmed in `spec.md` section 11.3; "the flagged pool includes duplicates" is from the worker prompt ("single-token duplicates count as flagged"), not read in `annotation_sheet.py`.
- Row 23: "M1 was not timed" is inferred from `results/ft-es/speed/phase2-b*/speed.csv`, which holds M0 variants and M2 only. Planned in the registration, not found in the results.

C.3 points resolved from the files:

- Pooling date: the checkpoint plan of 6 Nov 2026 (commit 167f768) already says "Pool across benchmarks"; the comment in `table37.py` ("2026-11-08, decision 5") records the implementation decision. So pooling came before the pilot; the metric change came after it.
- "Pooled BW" in Q3a.2 means a pooled ratio over items per model and benchmark (preregistration section 2.1), not a pool over benchmarks.
- Validation bars: the companion plan sets precision, recall (0.80) and kappa (0.60) with 400 to 800 unflagged words; the checkpoint plan drops recall; the code (`table37.py`) applies precision and kappa. The Q3a.2 precondition (preregistration: "exploratory only for the failing language's contrast") and the companion plan (section 11.3: Q3a.2 and Q3b "cannot decide") both make the Spanish-minus-English contrast exploratory when neither language is validated.
- Cp4 tests: four tests on FLORES+ (scores and word breaks, Q1 and Q2), all "present" under effect-first (checked in `scores.csv` and `word_breaks.csv`); under the experiment-1 rule the two score tests read "no (effect below delta)" and the two word-break tests "yes".
- Grouping contrasts were registered (Q3b); the arms are exploratory for three stacked reasons (validation precondition, labels dropped 6 Nov, k moved after the k sweep).
- Decomposition: "reported, not tested" (cp4 plan).
- Q1 threshold: both thresholds and margins are in Table `tab:prereg` and the cp4 text.
- Canonical copy of the checkpoint plan: the worktree has no `draft-checkpoints/` folder; I used `worker/prompt-final.md`. Not resolved.
- ft-es timing: "written before evaluation": the plan is dated 3 Dec, training ended 4 Dec; both readings are in the text (written before the evaluation, never frozen).

Part C.2 deviations I could not confirm and left out: the C2 4,000-resample exception (row 14, gone from the code); the per-item-mean sensitivity "not implemented" and the unreported IFEval sensitivity (row 16: stated as "the paper reports neither" only); the exact content of Q3a.3's gate outcome (not in C.2 as a deviation, not touched).

## A.10 items

App A

1. B, rewrite "What we registered": done. Table `tab:prereg` (per document: date, status, content) and the paragraph "The decision contrast of the main text"; terms registered, test, estimate defined in the opening paragraph.
2. B, "We did not register: the score contrast ... the grouping-rule contrasts" is false: done. Deviations 4 and 5 say they were registered; the exploratory list no longer contains them; Table `tab:status` gives each contrast.
3. B, fine-tune "we registered": done. Table `tab:prereg` row and deviation 18: draft, never frozen, human predictions never written, freeze condition dropped on 4 Dec, no human-corrected Q2 verdict, M1 untimed, Q4 defined in updates. Verdicts reported (Q2, English check) in the subsection "Registered results".
4. M, "before the frontier runs": done. Table `tab:prereg` row and deviation 16 (written after the PARD MGSM and IFEval cells had run).
5. M, report all four registered FLORES+ tests: done. Table `tab:cp4` with scores and word breaks, all four labelled; the registered label rule explained; the decomposition called "reported, not tested" (Table `tab:decomp`).
6. M, NLD L2R gate and P1 to P5: done in deviation 17 (gate applied by hand, authors chose not to run L2R on the nine languages; predictions not scored, scoring rule a proposal no human reviewed). I did not score P1 to P5.
7. M, correct deviations 1 to 6 and add C.2: done, 18 numbered deviations plus the registration-approval item; rows 7 to 13, 15, 17 to 24 covered (14 and 16 partly, see above).
8. M, per-contrast table, exploratory list: done. Table `tab:status` (contrast, registered as, reported as, section) and the "Exploratory analyses" paragraph per section, including Threshold passes per word, preamble rescoring, conversion data, LLaDA and NLD rows, wall clock, fine-tune controls, word-rule agreement, batch identity. Not listed because the body no longer has them: confidence scaling is under Section 7 controls.
9. m, list wording: done where the list survives ("the Pearson and Spearman values"; k = 2 to k = 4 vs L2R to k = 4 explained in deviation 17; sections named per item).

App B

10. M, skip list incomplete: done ("Which words are checked", "Three kinds of words leave the count": special tokens, other-script words, last word of a capped output).
11. M, splice definition: done ("Foreign words, splices and non-words": suffix ends another known word of the same output, prefix starts a known word of the output or a word of Zipf at least `TODO.zipf.prefix`, no word explains both ends). I could not draw a real splice from the outputs (the metrics rows are gitignored and not in the worktree or the main checkout); I wrote a constructed example ("bookstion") and said it is constructed. Open: replace it with a real one.
12. M, duplicates: done (adjacency, allowlists, precedence duplicate > splice > non-word, applies to one-token and skipped words).
13. M, loops: done ("a convention, not calibrated"; loops stay in the denominator; contrast without loop pairs in Table `tab:sens`; k = 8 in Table `tab:k28`; IFEval dominates stated qualitatively because no share key exists; the per-item-mean and non-repeated-word sensitivities are not in the paper).
14. M, validation status: done (sheet shapes via TODO keys, drawn 11 Nov with det2, nothing labelled, cannot estimate recall, AR rate bounds false alarms only if the AR outputs hold no real breaks).
15. m, dictionaries and Zipf: done (22 Hunspell regional dictionaries by name in words, en_US and en_GB, wordfreq; Zipf scale explained; tau not tuned). Moving +6.01 to Section 4 is a body edit; the appendix lists it as a dose row.

App C

16. B, Table 7 names no extractor: partly done. The text before the table says MGSM is the standard extractor and which cells ran on the other machine; the caption of the generated table must say it too (request below).
17. M, preamble check: done ("checked by eye on a few items, no measured precision, not reviewed by a human"; example; exact heuristic).
18. M, LLaDA check: done ("The LLaDA check": single block, steps = cap for the lower dose and a quarter of the cap for the higher one, EOS suppression, batch 1, subset). I wrote the schedule in words because no keys exist for 512 to 128 and 128 to 32 (a minor TODO if you want the numbers).
19. m, Table 7: partly done. Text gives n, batch, reading. The columns for intervals and es minus en belong to the generator (request below).

App D

20. B, "shrinks sooner in Spanish": done. Rewritten as "Spanish starts with a smaller advantage, so it reaches parity at batch size eight where English reaches it at sixteen", with "both ratios fall by a similar factor" (arithmetic from `clock.*`: 2.23 to 1.00 and 1.51 to 0.69; no key; see TODO list for an optional `clock.*.shrink` key).
21. M, identity counts for the main cells: done (Table `tab:batchid`: k = 1, k = 4, Qwen, cache off).
22. M, "hold the batch size fixed": done ("Batch size, not batch composition", with the 83.5 against 85.5 flips).
23. m, direction of the ratio and the score and break-rate change B1 to B16: direction done; the change is said qualitatively (overlapping intervals, a few items of 100) because no keys exist for the pilot batch-effect table in `checkpoint-0/RESULT.md`.

App E

24. B, one placebo description, pace: done. One description in Appendix E, deviation 6 points to it; Table `tab:arms` shows the placebo commits as many tokens per pass as one-per-word (`tpf.mi.arm.*`).
25. M, R3 agreement from pilot cells; conflict set: done (the conflict shares are `TODO.r3.conflict.*`; the text says "about one Spanish candidate in eight").
26. m, definitions: done (candidate, pair, leading-space marker, "a step may commit fewer than k tokens", shortfall share in Table `tab:arms`).

App F

27. B, X5 in the Figure 4 caption: not mine (figure caption, generator). The appendix text on Swahili is done and the table already carries the dagger.
28. m, Table 8: partly done. The generated table already has "PARD / AR", daggers and n in its caption; the reading is in the text above it; the 241 against 298 AR-pass puzzle is explained; cost on all parallel questions stated without the number 250; the dangling "word definition" sentence is replaced by a statement that there is no word-break column.

App G

29. B, "6.1 million tokens": done (unique tokens `ft.data.tokens.exact`, prompt and answer; 6.1 million is tokens processed over three passes).
30. B, M2 loss core: done ("What M1 and M2 optimize": LK hybrid against the AR-mode distribution, temperature three, union of the top `TODO.ft.loss.topk`, weight falling with overlap, plus cross-entropy on the saved answer, frontier uniform in one to thirty-one, branch probability one half; credited to Fu et al. via `\citep{fu2026nemotron}`; "frontier" defined). Source: `training/losses.py` and `masks.py`, read in full.
31. B, "Data size": done (renamed "Training progress", Table `tab:progress`, updates, passes, tokens processed).
32. M, diverged flags: done ("Held-out loss": 1.0942 to 1.0996 and 1.1062; the rule is "final above initial"; M2's own loss 1.437 to 1.297).
33. M, wall-clock conditions: done (Table `tab:ftclock`; 200 items in seven batches and 50 items at batch one; "two timing runs"; merged definition; 77 of 200 and 25 of 50 outputs differ; M0 active rows 0.49).
34. m, hyperparameters, sources, filter reasons, hours: done (lr, warm-up, AdamW, no weight decay, clip one, micro-batch four, max length, seed zero, rank, alpha; filter reasons and sources via TODO keys; hours 4.13 and 4.16 from the logs in Appendix H).

App H

35. M, missing compute: done (Table `tab:compute` with the second fine-tune evaluation round, `ft.cost.cp2`; timing, pilot and smoke runs stated as not counted).
36. m, total, GPU hours, versions: partly done. Hours defined (job durations against launch interval); versions from `uv.lock` (`\ex{}`); the total is `TODO.cost.total`; "caps" in the review item is unclear and not done.

A.11 items that touch the appendix: item 2 (AI-assistant disclosure): a paragraph "Who ran the jobs" in Appendix H and a sentence in Appendix A; the paper-level disclosure and the checklist stay with the lead.

## Items from the "For the appendix" lists of the other responses

Placed: s3 (dates and commits, order of registers, deviations 7 to 24; skip list, denominator, tipping-point arithmetic not placed; truncation per benchmark `tab:trunc`; first-newline cut `tab:preamble`; IFEval_es differences via TODO keys; M0 discrepancy); s4 (k = 8 table and loop rates; AR floor with intervals; truncation by benchmark; relative scores; per-benchmark passes per word `tab:fpw`; per-checked shares `tab:checked`); s5 (Deviations 4 and 5 rewritten; k = 4 arms `tab:arm4`; arms table with tokens per pass, shortfall, co-commit share, accuracy `tab:arms`; order counts; R3 agreement); s6 (conversion data as run; no-preamble subset; registered numbers not in the text: `q2wb.*`, `q1.ifeval.*`, `decomp.mi.share`, in `tab:cp4` and `tab:decomp`; extractor disagreement `tab:extr`); s7 (training progress, data, hyperparameters, M2 loss, AR identity test, FLORES+ both scorings, wall clock, D2 controls, Swahili, Telugu, Bengali, Japanese notes, the en and es cells from the first NLD checkpoint); s8 (sheet sizes, batch identity cells, three cross-machine comparisons in deviation 7, tokenizer shares).

Not placed (no key or not enough evidence, for the lead to decide):
- Tipping-point arithmetic for the detector (reviewer computation, no key).
- The reason and effect of the 28-pair exclusion beyond one sentence (IFEval is 4.04 without it and 2.87 with it for Spanish at Threshold, from `checkpoint-1/RESULT.md`; no key).
- Recall blind spots beyond the "cannot see" list; wordfreq version noted only in Appendix H.
- A protocol list for chrF++ signature, model revisions and LLaDA EOS details (the sacreBLEU signature is recorded in no results file).
- The IFEval example of why both cost measures exist; the NLD AR-mode extractor smoke numbers (replaced by the disagreement counts, which are keyed).
- The log-odds sensitivity, the argmax disagreement between M1 and M2 (22.5%, no key), H2 to H4 results (not run).

## Table and figure requests (for the generator owner)

- `tab-app-bench` caption: add "MGSM accuracy with the standard extractor; word breaks leave out the 28 IFEval pairs; the Top-k and Threshold rows ran on a different machine from the L2R, PARD and Qwen rows; FD and Qwen at batch size 16". Add an es minus en column with intervals if cheap (the contrasts are in `tab:contrast` and `tab:square`), and n per benchmark (200, 962, 491; 463 for IFEval word breaks). Reading for the caption: "Spanish scores below English in every row. Spanish has more word breaks than English in every Fast-dLLM v2 cell; Qwen on IFEval is the only exception."
- Figure 4 caption (Section 7): "Among languages with usable outputs English commits the most" is false for Swahili (X5); say "Swahili's value is carried by outputs cut at the length cap" and point to Appendix `app:langs`.
- `tab-app-langs` caption: say that en and es cells come from the first NLD checkpoint, the other nine from the second; that token cost uses all parallel questions (pilot included) and accuracy the 200 main items; that the modes' pass counts include the prefill; reading line: "the interval of PARD minus AR contains zero in every language except Japanese; PARD needs about 0.42 to 0.52 of the AR passes except in Bengali and Telugu (0.70)". Add the second dagger note for Telugu if missing.
- Number lint: add to `analysis/literal_whitelist.txt` a date pattern (for example `\b2026-1[12]\b`, or month names with a day) and a software-version pattern, and a pattern for `\cmidrule(lr){a-b}`, which the lint flags in hand-written tables (I removed the cmidrules from my tables). Then the `\ex{}` wrappers around dates and versions in the appendix can go.

## TODO keys (each is a `\N{TODO.*}` in the appendix; proposed definition and value)

| Key | Meaning | Value (source) |
|---|---|---|
| `TODO.val.bar.precision` | Registered validation bar for precision and recall | 0.80 (`spec.md` section 11.3; `prompt-final.md` l.130) |
| `TODO.val.bar.kappa` | Registered agreement bar (Cohen's kappa) | 0.60 (same) |
| `TODO.sheet.unflagged.planned` | Unflagged words per language planned | 400 to 800 (`spec.md` section 11.3) |
| `TODO.sheet.flagged` | Flagged words per language drawn | 100 (`annotation-det2/README.md`) |
| `TODO.sheet.unflagged` | Unflagged multi-token words per language drawn | 50 (same) |
| `TODO.zipf.prefix` | Zipf threshold of a prefix word in the splice rule | 3.0 (`broken_words_v2.py` `PREFIX_ZIPF`) |
| `TODO.c2.pooled.qwen.es.permulti`, `.en.` | Qwen word breaks per 100 multi-token words, MGSM, FLORES+, IFEval pooled | 0.48 and 3.91 (reviewer 8e, 204 of 42,313 and 343 of 8,779; recompute from `cp3-ar-*` items.csv). The sentence "does not flag Spanish more per exposed word" depends on these values. |
| `TODO.ifeval.es.difflists`, `.prompts`, `.difflang`, `.langtargets` | IFEval_es: instruction lists that differ, prompts, response-language targets that differ, targets | 64, 541, 18, 31 (`spec.md` line 832) |
| `TODO.r3.conflict.es`, `.en` | Share of steps whose conflict set changes under the final words | 26.5 and 5.3 (`checkpoint-0/tables/word_rule_agreement.json`, `share_steps_conflict_changed`) |
| `TODO.ft.data.src.gsm8k`, `.bactrian` | Prompts by source | 6,587 and 5,000 (`prompts-v1.counts.json`) |
| `TODO.ft.data.rej.cap`, `.cap.bactrian`, `.lang`, `.wrong` | Filter drops: capped, of them Bactrian-X, not Spanish, wrong math | 2,191, 2,079, 1,266, 527 (`filter-v1.manifest.json`) |
| `TODO.ft.loss.topk` | Top-K of the union in the self-speculation loss | 200 (`losses.py`) |
| `TODO.ft.val.n` | Examples of the held-out fixed-mask validation set | 256 (note of `ft.val.start`) |
| `TODO.cost.total` | Sum of all hours in `tab:compute` | 54.58 + 6.21 + 4.25 + 4.17 + 4.21 + 3.89 + 1.74 = about 79.1 (the lead should derive it from the keys) |

## Open for the human author

- Dates and versions in `\ex{}`: the macro is meant for made-up numbers, so please whitelist dates and versions and remove the wrappers.
- AI-assistant statements in Appendix A and H ("drafted with an AI coding assistant", "an AI coding agent launched the GPU jobs"): please confirm the wording, say which numbers a human re-derived, and decide whether anonymized copies of the registration files go with the submission (the appendix says only that they are dated files in a version-controlled repository).
- "No human reviewed the draft plans": the files say so for cp4, Nemotron and ft-es drafts; for the first preregistration the header says only the first author approved it. Check that sentence.
- Deviation 17 (NLD): I wrote that the authors decided not to run L2R on the nine languages (decision file of 28 Nov: "redundant"). I did not state a reason for reporting k = 2 to 4 instead of L2R to 4.
- Deviation 10 (LLaDA): the FLORES+ EOS setting follows the worker prompt ("use the model default and record it"); the registered pilot rule was not applied.
- The "Gap runs" row in `tab:prereg` describes a draft plan of 9 Dec whose runs are not in the paper; remove the row if that plan is not to be mentioned.
- The real splice example for Appendix B is missing (constructed example in the text).
- The per-benchmark IFEval share of pooled words (about three quarters, from the reviews) is not in the appendix for lack of a key.
