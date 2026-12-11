# Final check: 8-page main text against the new appendix (A to H)

Read `sections/*.tex`, `reviews/material/*.txt`, `paper.txt` and pages 1 to 18 (PDF 09:39, newer than all sections). Not reviewed by a human.

1. All 14 main-text and Limitations pointers land in the right appendix section. Three of their targets are flawed: D's definitions, D's wall-clock n, and A's extra-gap status.
2. Four must-fix items: a broken `\N` that prints "Ndesign.ft.confscale.lo" (p. 17); "first and second NLD-3B checkpoint", which reads as two sets of weights; D defining the prefill both ways; and the extra gaps called "registered" in Table 8 and A but "planned estimates" in Section 6.
3. The cut left terms undefined in the appendix: checkpoint, snapshot, first experiment, label line, extracted translation, and P1 to P5.
4. Format passes. Content ends on page 8, the abstract has about 194 words, the floats are within one page of their first mention, and there is no overfull box.
5. The ending is thin. The Conclusion and the abstract omit RQ4, and Section 7 gives −16.0 chrF++ without a reading.

## Problems

| Where | Kind | Severity | Exact fix |
|---|---|---|---|
| G Checks: "$s = $ N{design.ft.confscale.lo}" and "…hi}" | FORMAT | must fix | `$s = \N{design.ft.confscale.lo}$`, `$s = \N{design.ft.confscale.hi}$` |
| F: "from the first \nld checkpoint and the other nine languages from the second"; A and H use "checkpoint" and "snapshots" undefined | WRONG | must fix | F: "…from the first evaluation stage of \nld and the other nine from the second (same weights)". A, after paragraph 1: "A \emph{checkpoint} is a stage of an experiment after which a human read the results before the next jobs started; a saved training state is a \emph{snapshot}." |
| D Definitions: "Forward passes per answer include the prefill. Prefill and block-commit forwards are left out, so against AR they are real compute." (Section 3 points here) | CONTRADICTION | must fix | "In the first experiment tokens per pass divide by the decoding passes only: the prefill and the commit pass closing each block are left out, though against AR they are real compute. Forward passes per answer (Tables~\ref{tab:app-langs},~\ref{tab:finetune}) count every pass, the prefill included." |
| Table 8 caption "marked †, registered as estimates after the PARD gap was known"; A Table 4 row 3 "were registered after…" vs 06 "planned estimates without a test". A's definition (written "before the runs") excludes them. | CONTRADICTION | must fix | Caption (`analysis/tables.py`): "…the two marked $\dagger$, planned estimates without a test, written after the \pard gap was known (Appendix~\ref{app:prereg})". A row 3: "…are planned estimates written after the \pard gap was known, not registered" |
| A, "The \nld predictions": P1 to P5 never stated; the P2 and P3 cells appear nowhere | GAP | should fix | "P1: AR mode and \ltr within three points (\ltr \N{nld.acc.l2r.es}, \N{nld.acc.l2r.en}; AR \N{nld.acc.ar.es}, \N{nld.acc.ar.en}). P2: $k = 4$ loses against \ltr, Spanish loss not larger (\N{nld.acc.k4.es}, \N{nld.acc.k4.en}). P3: Spanish $k = 4$ breaks below \fdv's (\N{nld.wb.mgsm.k4.es} vs \N{wb.mgsm.k4.es}). P4: \pard further from AR in Bengali, Swahili, Telugu than in German, Spanish, French, Japanese, Chinese. P5: tokens per pass fall as token cost rises." |
| 08: no RQ4 result (the abstract has none either) | GAP | should fix | Append: "Across ten languages \pard shows no detectable accuracy loss against the AR mode of \nld but saves a smaller share of passes than in English in eight of nine (point estimates), and a pilot fine-tune raises Spanish tokens per pass from \N{ft.tpf.m0.es} to \N{ft.tpf.m2.es} without ruling out a quality loss." The Conclusion still ends on page 8. |
| 07: "−16.0 chrF++ … (first-line scorer, not rescored)" under "no detectable loss". G: \N{ft.flores.labelline.m0} of \N{ft.n.flores} PARD outputs open with a label line. | GAP | should fix | "…(first-line scorer, not rescored; \N{ft.flores.labelline.m0} of \N{ft.n.flores} \pard outputs of these weights open with a label line, Appendix~\ref{app:finetune}, so the first line may not hold the translation)" |
| 07 "extracted translation"; G "extracted chrF++", "label line": undefined (cut) | GAP | should fix | G FLORES+, first: "Most M0 outputs open with a label line, a first line that only announces the translation; the extracted score skips label lines and preambles." |
| Table 12 "Time": only merged 0.86; the evaluated M2 is 1.24 and the merged copy differs on 77 items | WRONG (selective) | should fix | Cell `\N{ft.clock.unmerged.b32} (merged \N{ft.clock.merged.b32})`; caption: "with the adapter at run time and, in parentheses, merged" |
| D, H, Table 13: "first experiment" undefined | GAP | should fix | D, first: "The \emph{first experiment} is the \fdv, \qwen and \llada study of Sections~\ref{sec:rq1} to~\ref{sec:rq3}." |
| A Table 4 row 1: "$k = 2$, $k = 8$ … (Table~\ref{tab:deviations})" | BROKEN POINTER | minor | "$k = 2$ and $k = 8$ (Table~\ref{tab:sens}), the all-subtype metric (Table~\ref{tab:deviations})" |
| A row 3 "All four tests (Appendix C)": the chrF++ test is in Section 6. C "margin of 0.25 (Appendix A)": A gives no margin. | WRONG PLACE | minor | "(Section~\ref{sec:rq3}, Appendix~\ref{app:bench})"; A row 3 Registered: "…scores (threshold \N{q.threshold.chrf}) and word breaks (margin \N{q.delta.wb})…" |
| C: interactions +0.23, +0.45 without direction | GAP | minor | "…of \ltr minus \pard for chrF++ and \pard minus \ltr for word breaks" |
| C: "Table 2 gives the rates"; "18 of 31 instructions" | WRONG | minor | "gives the rises"; "31 response-language instructions" |
| E Order of commits: benchmarks unnamed (key: MGSM + IFEval) | GAP | minor | "At $k = 1$ in Spanish (MGSM and IFEval), …" |
| Lim 9 says 48 items; D's wall-clock paragraph gives no n | GAP | minor | D: "on \N{clock.en.b16.n} MGSM pilot items" |
| G "Both planned checks" vs "registered" elsewhere; "256 validation examples" vs Data "397" | CONTRADICTION | minor | "registered checks"; "\N{ft.val.n} of the \N{ft.train.val} validation examples" |
| 07 "one of eleven uncorrected comparisons" after "ten languages" | CONTRADICTION | minor | "one of ten" |
| Lim 1 "should survive" (B: hypothesis); Lim 12 "; At" | WRONG / FORMAT | minor | "…should survive (a hypothesis; Appendix~\ref{app:metric})"; "; at" |
| A "four of the six carry 'draft'": Table 4 shows three | GAP | minor | "…(three in Table~\ref{tab:plans} and the omitted 9 December plan)" |
| B reads FLORES+ words on the first line, where 15.9% of L2R Spanish outputs are preambles (06); the 05 PARD−L2R test inherits this | GAP | minor | 05 after +0.47: "(first line, so preambles enter it)" |
| 06 preambles and conversion data, and 05 order counts: no appendix pointer | MISSING pointer | minor | Add "(Appendix~\ref{app:bench})" twice in 06 and "(Appendix~\ref{app:grouping})" in 05 |
| F repeats 07's FLORES+ sentence and Table 11's Swahili and Telugu notes; G Checks repeats 07 and the Table 12 caption | DUPLICATE | minor | Delete those F sentences (keep Bengali); in G keep only M1's English interval and the loss values |
| Table 4: first column justified, so its words are spread out (p. 13); Tables 6, 7 and 10 float two pages from their sections | FORMAT | minor | `>{\raggedright\arraybackslash}p{…}`; `\FloatBarrier` before C, E and F |

## Checked and found correct

- **Pointers:** 14 from the main text and the Limitations, all in the right section (3 flawed targets, above). About 17 from the appendix into the main text, all resolve. The PDF numbering puts Tables 8 and 9 in C and Table 12 in G, as the main text says.
- **Appendix numbers:** about 55 checked, all correct in sign, unit, scope and direction:
  - Table 7 against Table 2 and Section 4: 9
  - Table 9 steps and effects: 14
  - order counts giving 60.8, 17.8, 28.5 and 4.0: 6
  - NLD-3B pass ratios, "eight of nine" and the pooled +0.5: 5
  - Table 12 and the M0 −2.0: 7
  - Table 8 and the 3.5 + 15.0 + 1.5 decomposition: 6
  - Table 10 against Figure 3: 5
  - the pairs 663 and 1,625, and the compute total: 3
- **Consistency across parts:** 17 quantities agree, among them the main contrast and its status, k = 8, the detector floor, batch sizes, τ, caps, 28 excluded pairs, 400/400, the −2.0 rerun, the extractor disagreements, 86.7%, the wall clock and the loop share.
- **Anonymity:** no names, user names, paths, hashes or URLs.
- **Floats:** Fig. 1 and Table 1 on p. 1, Fig. 2 and Table 2 on p. 4, Fig. 3 on p. 5, Table 3 on p. 6, Fig. 4 on p. 8.
- **Reading:** the abstract, the findings and the Conclusion match Sections 4 to 6, and RQ1 to RQ4 are balanced (about 1.2 to 2 columns each).
