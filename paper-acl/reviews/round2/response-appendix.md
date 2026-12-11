# Round 2 response: Appendix (`sections/10-appendix.tex`)

Reviews answered: `s8-appendix-evidence.md` (main), `s8-conclusion-newcomer.md`, `s3-setup-arr.md`, `s3-setup-evidence.md`, and the appendix items of `s5-rq2-arr.md`, `s5-rq2-evidence.md`, `s7-rq4-evidence.md`, `s7-rq4-newcomer.md`. Only `sections/10-appendix.tex` was edited. No human has reviewed these changes.

Checks: `python analysis/keys_used.py sections/10-appendix.tex --values` prints 612 keys and no missing key (exit 0). `analysis/check.py` showed 7 literal-number failures in the file; I fixed all of them (8B/3B model names, "tier zero/two") and could not re-run the full check to the end because it ran past the tool timeout; re-run it. A scratch copy compiled outside the paper folder (pdflatex, two passes): no overfull box and no undefined reference in the appendix. The three `Undefined paper number: TODO.nld.p4.tier0`, `TODO.nld.p4.tier2` and `TODO.nld.corr.acc.nine` errors in that build come from another section (Section 7), not from the appendix. No tabular row ends in a single backslash (checked by script: 140 rows end in two).

## Per item

### s8-appendix-evidence

| Item | Status | How |
|---|---|---|
| B1 sancada | done | Appendix B now says "sancada" is a non-word in a real NLD-3B output (Top-k k = 4, FLORES+), that no other word of that output ends in "ada" so it cannot be a splice, and that "sancionada" (L2R output) plays no part because the rule reads one output. Real splice added: "semra" = "sem" + "ra", donor "maestra", Fast-dLLM v2 one-per-word k = 4, Spanish MGSM. I checked both rows in `results/.../metrics/broken_words@2/*.jsonl` of the main checkout (stored `non_word` and `splice` labels, donor field). "bookstion" is kept and called constructed. |
| B2a gap-run row | done | Row rewritten from `specs/paper_gaps/preregistration.md`: H2 one cell (plain Top-k k = 2, Fast-dLLM v2, MGSM, other machine, no Threshold rerun), H4 five languages (es, en + de, fr, ru, three new) for NLD-3B and Fast-dLLM v2, H3 threshold sweep M0, M1, M2 plus two extra M0 thresholds. |
| B2b dev. 18 sweep | done | "registered threshold sweep of M0, M1 and M2 is not run". Also in the Table prereg fine-tune row. |
| B2c dev. 19 drafts | done | Recounted in `specs/`: headed draft are the first preregistration, the checkpoint-4 plan, the fine-tune plan and the gap-run plan (4 of 6 documents; the NLD plan is headed frozen; the checkpoint plan of 6 Nov is not headed draft). "Three later plans are headed draft". The opening says the first preregistration records that no human other than its approver reviewed it, and the fine-tune and gap-run plans record that no human reviewed them. |
| B2d approval | done | "File unchanged since 2 November 2026, approval line names no file version". |
| M1 batch composition | done | Heading "Batch size, batch composition and code revision"; "we cannot say whether the batch composition or the code revision moved these items"; cites the 400 of 400 replicate as the difference from run-to-run noise. |
| M2 label | done | App A paragraph and dev. 3 now say: preregistration makes the contrast exploratory without a passed validation; checkpoint plan and released table say Yes, unvalidated, exploratory = false; we apply the stricter rule. Table status row says the same. |
| m1, m2, m3 | not mine | Conclusion and abstract items. |
| m4 | done | `tab:k28` caption and paragraph: pooled and IFEval negative at k = 8, MGSM and FLORES+ positive (values by `t37k8.*`). |
| m5 | done | "word breaks have no relevance threshold"; the "not relevant" clause is restricted to the two score tests. |
| m6 | partly | Dev. 17 says the humans applied the gate as registered and the statistic read "skip". The statistic values (es -1.0, en 0.0 with intervals) have no registry key, so they are not printed. |
| m7 | partly | App D says the pilot rates count all subtypes, duplicates included, and that the MGSM-only contrast moved between batch sizes, with no interval. The 13.2 and 9.6 values have no key, so they are not printed. |
| m8 | done | "tokens of Table progress". |
| m9 | done | Active set as `losses.py` defines it (frontier to the first student argmax error, or the last position with a target), the paper's set starting at its first draft position, the update loss as a block-weighted average of the two branches. |
| m10 | partly | "shares the idea of Najafgholizadeh et al., whose method uses no teacher". The reading log `bib/group1-reading.md` still lacks section 3.3 of Fu et al., where the loss is: a human or the lead must add it. |
| m11 | done | App C Protocol says the IFEval_es counts come from a line marked reported by an agent and not verified. The registry still marks them measured: for the lead. |
| m12 | not mine | Limitation 9. App D already says "the only wall-clock comparison with an AR model". |
| m13 | done | Letter-run words "before the pilot ended"; the status row split into the square (reported, not tested) and PARD against Threshold (not registered). |

### s8-conclusion-newcomer

| Item | Status | How |
|---|---|---|
| App A model size ("the 8B NLD-3B") | done | "The preregistration named the 8B model of the Nemotron-Labs-Diffusion family, to run if a gate passed. The NLD plan names the 3B model and lists the 8B as a non-goal." |
| B1 "no interval for LLaDA" | done | App C prints the LLaDA rise with its interval (`llada.*.rise.diff.ci`, the values Table 3 prints) and points to `tab:contrast`. |
| "The control used" | done | "The check used". |
| Heading "Batch size, not batch composition" | done | Renamed. |
| "Checkpoint" defined once | done | App A: checkpoint = stage after which a human read results; training state = snapshot (renamed in Appendix G, Table progress and the Table prereg fine-tune row). |
| Stale pointers (item 3, 6.1 M) | done | Dev. 3 now draws the label consequence; Appendix G points to Table progress. |
| Orphan appendices C, F, G, H | partly | Every appendix opens with a sentence naming the section it supports, and Appendix A opens with a map. The main text still must cite F and H, and should cite C, D and E more (below). |
| "Map at the head of the appendix", headline deviations first | done | Opening of App A: map of B to H and the deviation items that touch the headline (metric, validation, decision rule, machines). The deviations were not reordered. |
| App B: splice example | done | See B1. |
| M3, M1, M2 consistency, minor wording of the conclusion | not mine | Main text. |

### s3-setup-arr / s3-setup-evidence

| Item | Status | How |
|---|---|---|
| N2 `tab:k28` caption | done | See m4. |
| N3 k = 8 fall as hypothesis | not done | The reviewer's check divides by non-repeated words (+6.52, +12.15, +9.01); those values have no key. The text keeps it as a hypothesis and says we did not test it by dividing by non-repeats. Needs a key and a row in `tab:sens`. |
| N4 metric change without result | not mine | Section 3. The appendix already gives `t37all.*`. |
| N5 IFEval not parallel; registered IFEval sensitivity unreported | not done | App C already says IFEval_es is not parallel. The sensitivity without language and length instructions (reviewer: +3.2 on 434 pairs against +2.4 on 491) has no key; dev. 14 still says the paper reports neither. |
| N6 recall bias direction | done | App B bullet: recall may be lower in English (the direction of Section 4, which would enlarge the contrast) or in Spanish (which would shrink it); unknown which; both hypotheses; recall unmeasured. Section 4 line 28 and Section 3 should adopt the "either language" wording. |
| "family of five" reads as two contrasts | done | "a family of five tests ... the five are model and benchmark cells". |
| Truncation sensitivity both registered and exploratory | done | Removed from the exploratory list; points to dev. 14. |
| App l.280 "not relevant" | done | See m5. |
| s3-evidence N4 (label) and N5 (batch composition) | done | See M2 and M1. |

### s5-rq2 / s7-rq4 appendix items

| Item | Status | How |
|---|---|---|
| s5 N1, N4 planned rerun and Table 7 row | done | Row and dev. 7: the rerun repeats the plain Top-k k = 2 cell on another machine and does not rerun Threshold. |
| s5 N2/N8 no-adjacent-pair "blind" | done | App E: NAP cuts most same-word co-commits (`mech.nap.es.cocommit.share`); added the five arms in order of co-commit share and break rate (`mech.*`, `arm.*.wb.pooled.es`): they fall in the same order, so the placebo and random-paced are weak doses. |
| s5 N3 order shares | done | App E "Order of commits": 60.8% of k = 1 breaks on out-of-order words; 46.6% of the breaks under one-per-word; in-order words break at 10.2 against 4.0 per 100 multi-token words; the no-co-commit share is called a manipulation check; reading is a hypothesis. |
| s5 N10 word-length control | not done | No key. |
| s5 evidence N2/N3 registration of grouping, Section 5 exploratory | done | Dev. 5, `tab:status`, `tab:arm4` text: registered at k = 4 were one-per-word against plain Top-k, no-adjacent-pair and the placebo; random-paced was not; Section 5 exploratory except the FLORES+ word-break test (dev. 16, label `dev:cp4`). |
| s7 N2 merged copy vs evaluated M2 | done | App G wall clock: adapter at run time is the evaluated M2; merged is a separate bf16 copy with higher peak memory; 123 of 200 identical at B = 32; accuracy and tokens per pass of both. |
| s7 N3 "run variation" | done | See M1. |
| s7 N6 label line | done | Defined in App G FLORES+ paragraph; direction en to es stated. |
| s7 N7 jargon, N8 held-out loss "rose slightly" | done | "rose slightly" in App G. |
| s7 N1, N4, N5, N9, N10 | not mine | Section 7 and Figure 4. |

### Requested by the lead

| Item | Status | How |
|---|---|---|
| M2 loss and active set; timed merged model as a separate copy | done | App G. |
| Registered predictions of the Nemotron plan | done | New `tab:nldpred`: P1 to P5 beside registered cells only (`nld.acc.*`, `nld.wb.mgsm.k4.es`, `wb.mgsm.k4.es`, `nld.dacc.*`, `nld.corr.*`). Read, not scored: the plan's scoring rule is a proposal no human reviewed. P1 holds within one point by point estimates, but the paired intervals the proposed rule needs are not keyed; P2 holds for the loss and by point estimates the Spanish loss is the larger; P3 holds, intervals do not overlap (unpaired); P4 is not supported by point estimates (largest difference is Japanese, tier two); P5 has the predicted sign (Spearman -0.51 over eleven languages, -0.35 over ten). |
| FLORES+ paired differences of NLD-3B | done | New `tab:nldflores` (`nld.dchrf.flores.*`), with the paragraph: PARD and L2R Spanish -16.0 against +1.7 and +1.8 in English; k = 2 and k = 4 do not show the fall; first-line cut caveat; preamble share measured for Fast-dLLM v2 only and these outputs not rescored. `tab:status` has the two new rows. |
| Appendix B direction of recall bias | done | See N6. |
| Appendix C and "two runs of the base model" | done | App D, see M1. |

## Citations the main text needs

I do not edit the main text. Appendices with no or too few pointers, and the main-text sentence that should cite each:

- **Appendix F (`app:langs`, no citation at all).** Section 7, the paragraph with the eleven-language results and Figure 4 (also the caption of Figure 4): "Table~\ref{tab:app-langs} and Appendix~\ref{app:langs} give the numbers behind Figure~\ref{fig:languages}, the Swahili and Telugu diagnostics and the tokenizers". The Swahili and Bengali sentences should cite it too.
- **Appendix H (`app:compute`, no citation).** Section 3, "Machines and determinism" paragraph, or the first sentence of Limitations: "Appendix~\ref{app:compute} gives the hours and who ran the jobs".
- **Appendix C (`app:bench`).** Section 3 and the Conclusion cite it. Add: Section 6, the sentences on the first-line cut and preambles, on the two MGSM extractors and on the conversion-data check ("Appendix~\ref{app:bench}"); Section 4, the sentence on truncation and the sensitivity without capped pairs; Section 3, the LLaDA description ("the LLaDA check, Appendix~\ref{app:bench}").
- **Appendix D (`app:batch`).** Cited by Sections 3 and 7. Add to Section 7, the sentence "two runs of M0 ... differ by -2.0 points", and Limitation 5: "Appendix~\ref{app:batch}, batch composition and code revision".
- **Appendix E (`app:grouping`).** Cited once in Section 5. Add to the order-of-commits paragraph of Section 5: "counts in Appendix~\ref{app:grouping}", and to the sentence that describes no-adjacent-pair and random-paced.
- **Appendix G (`app:finetune`).** Cited once in Section 7 (line 74). Add to the sentence that describes the M1 and M2 losses (Section 7, "M1 uses the masked-diffusion loss ...").
- **Appendix B (`app:metric`).** Cited in Sections 3 and 4. Add to the Section 4 sentence on the recall bias: "Appendix~\ref{app:metric}, what the detector cannot see".
- **Tables new in this round.** `tab:nldflores` and `tab:nldpred` (Appendix A) should be cited in Section 7 where the NLD-3B FLORES+ result and the predictions are mentioned.

## Open for the human author

1. **H2 machine.** The guide says the rerun is on "another machine" and the round-2 reviews say a "third VM". `specs/paper_gaps/preregistration.md` in this worktree runs the cell on `fs-l4`, the machine that ran checkpoints 2 to 4 (the "second machine" of the paper), and has no PARD replicate (guide item 13 mentions one). I wrote "another machine" and "the plain Top-k k = 2 cell". Check against the launch plan.
2. **Keys missing for three numbers** that reviewers asked for: the L2R gate statistic (es -1.0, en 0.0, with intervals); the pilot MGSM-only contrast at B = 1 and B = 16 (13.2 and 9.6); the k = 2, 4, 8 contrasts with non-repeated words as denominator (+6.52, +12.15, +9.01), plus the IFEval sensitivity without language and length instructions. Each needs an entry in `analysis/` before it can be printed.
3. **The count of draft plans** (four of six documents, three after the first) rests on the headers in `specs/`. The first preregistration's line "No other human has reviewed it" is quoted from its header. Confirm the wording.
4. **Reading log.** `bib/group1-reading.md` lacks section 3.3 of Fu et al. (Eqs. 6 to 9, pp. 6 to 7), which the loss paragraph relies on (the evidence reviewer read it in the PDF).
5. **P1 and P4 scoring.** The NLD plan's proposed scoring rule needs paired intervals for AR against L2R and the mean absolute difference per tier; neither is keyed. I read the predictions from point estimates and say so.
6. **Preamble share for NLD-3B** is unmeasured. The `tab:nldflores` reading leaves the first-line cut as an untested hypothesis. Rescoring the NLD FLORES+ outputs with the extractor would settle it.
7. **Anonymity.** The appendix contains no names, paths or VM labels; registry notes do ("Ciro's VM", "Franco's VM") and must not ship in an anonymous supplement.
8. **Length.** The appendix grew (about 12,200 words by the checker, which counts macros and keys). No cap applies this round; Table checked, Table fpw and the order counts could move to supplementary material.
