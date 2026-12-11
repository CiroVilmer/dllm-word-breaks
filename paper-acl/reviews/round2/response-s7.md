# Response to the round-2 reviews of Section 7 (RQ4)

File: `sections/07-rq4.tex`. Words (`keys_used.py`): before 1299, after 1298. Check: three keys are missing on purpose
(`TODO.nld.p4.tier0`, `TODO.nld.p4.tier2`, `TODO.nld.corr.acc.nine`); all other keys exist.

## Review items

### ARR
- N1 MAJOR (competence; disowned Swahili point): partly done. The ten-language values are kept, with Spearman first, and the text says both ten-language values include Swahili and that nothing rests on them. The competence sentence is written with `TODO.nld.corr.acc.nine` (reviewer value +0.96 over nine languages, exploratory). No registered key has it, nor the nine-language values with token cost, nor Swahili's uncut outputs (`nld.corr.*` has only the eight keys the section prints).
- N2 MAJOR (the time is not the evaluated model's): done. "As evaluated, with the adapter applied at run time, M2 takes 1.24 of M0's time ... despite more tokens per pass"; then the merged copy (0.86), and that it differs from the evaluated M2 on 77 of 200 outputs. Not done: the 1.24 in Table 6 (request below). I did not write "22% fewer passes": no key.
- N3 MAJOR (P4 and P5): partly done. P5 is named in the Question and in the correlation paragraph with the Spearman keys (negative, as expected, imprecise). P4 has no registered key for the tier means: the sentence is written with `TODO.nld.p4.tier0` and `TODO.nld.p4.tier2` and says "not borne out" on the strength of the ARR's recomputation (tier 0: 1.5, tier 2: 1.8 points; I checked it by hand from `nld.dacc.<l>.est`, which is not a registered value). The human must confirm the keys, or replace the sentence by a pointer (Appendix A says the predictions are not scored).
- MINOR FLORES+ of the fine-tune: done. The extracted-translation loss (-0.59 [-0.92, -0.27]) is read as small and inside the 1-point threshold; the first-line rise is reported with a hypothesis for it; the gain +0.15 has no interval in the text (the key has one: `ft.dtpf.flores.m2.ci`), no words to spare.
- MINOR Figure 4 caption (English hollow): done in the caption (English "also hollow", Swahili named by grey and dagger). The figure itself: request below.
- MINOR "leaves its predictions unchanged": done ("each position's top token"); and added that rescaling confidence alone reaches M2's tokens per pass.
- MINOR M1's English value: done (`ft.dacc.m1.en`). "Against M1" in the Introduction: other section.
- MINOR stale text in Introduction and App. G: other sections (see "Open").
- MINOR "did not fall": done ("rose slightly").
- MINOR "nine of the ten": done ("eight of the nine other languages with usable outputs", point estimates of a ratio without intervals).
- MINOR readability: done. Forward-pass paragraph opens with the result; the pooled tokens-per-pass sentence is cut; Spearman first.

### Evidence
- N1 MAJOR: see ARR N1 (same item).
- N2 (against M1): other section.
- N3 "about as much as Spanish": done ("somewhat less than Spanish").
- N4 Figure 4: caption done; figure request below.
- N5 "run variation": done ("two runs of M0 of the same model and decoder, made under different code revisions and batch composition"). Limitation 5 is another section.
- N6, N7 (App. G): not mine.
- N8 (1.24): done.
- N9 ("-1.0 points from M2"): done ("accuracy -1.0 [-6.0, +4.0] points against M2").
- N10: done here; Introduction and Conclusion are other sections.
- N11 (pooled +0.68 label): the pooled value is no longer in the text (moved to the table request).

### Newcomer
- N1 MAJOR (caveats bury results): done. Every results paragraph opens with its finding. The pooled sentences left the text; the pooled +0.68 goes to the Table 6 caption (request). I did not add the proposed three-sentence summary: it would add length.
- N2 MAJOR (wall clock): done (second bf16 copy is named "a second copy of the weights", 0.86, 77 of 200 differ, pointer to App. G for the engine effect). Not in the text: the 85.5% accuracy and 3.07 tokens per pass of the merged copy, and "engine choices move the ratio as much as the adapter": no room; both are in App. G.
- N3 MAJOR (run variation): done in the text and in Table 6's caption request. Limitations 5: other section.
- N4 MAJOR (Spearman first): done; no Spearman interval exists, said in the text.
- N5: done here (see ARR). N6 (FLORES+): partly done (en to es, reason, threshold). Not done: the base value (1.52 to 1.67) and the definition of "label line" beyond "opens with a label line". N7 (jargon): done for "self-speculation", "sampler", "PARD alignment", "learned parallelism", "native scripts". N8: done for word breaks (0.21 to 0.17), logit scale and held-out loss. N9: "+0.68 of its final +0.81" done; Swahili's value against English's done; the bridge to the pilot is one clause in the opening question ("where the saving is smaller"). N10: figure requests below.
- Guide item 10 (NLD-3B FLORES+): done, two sentences: PARD minus AR mode, -16.0 [-17.7, -14.4] into Spanish and +1.7 [+0.9, +2.6] into English; Top-k at k = 4 shows no drop (+1.9 [+0.2, +3.6]); first-line cut scores a preamble; not rescored. L2R shows the same drop as PARD (`nld.dchrf.flores.l2r.es`, -16.0); not stated for lack of words.
- Guide item 12: done. Guide item 11: done (eight of nine, point estimates).

## Cut (to stay at 1298 words)
- Pooled tokens-per-pass values by language (Table 23 has them) and the sentence defining the averaging as a lead.
- Telugu's scores; the Swahili duplicates per 100 words and the cut/uncut output counts; the sentence "Fewer passes are not less time" with its pointer to Appendix B.
- The Fayyaz et al. comparison sentence (r and the sign flip); the Introduction and Background still cite the paper. Needs the human's decision if the sign statement should stay in the paper.
- The definition sentence of token cost (the caption of Figure 4 has it); the memory in GiB; the label-line counts (787 of 962 and 747); the English-to-Spanish FLORES+ chrF++ interval of the first-line score.
- "Only Japanese excludes zero" in the Figure 4 caption (the text says it).

## Table and figure requests
- Table 6 (`tab-finetune`): add a time row "as evaluated (adapter at run time)": `ft.clock.unmerged.b32` (1.24) beside `ft.clock.merged.b32` (0.86). Caption: pooled tokens per pass `ft.tpf.pooled.m0.es`, `.m1.es`, `.m2.es` and `ft.dtpf.pooled.m2.es.est` with `.ci` (exploratory), the M1 English accuracy change (`ft.dacc.m1.en.*`), and "the two runs of M0 differ in code revision and batch composition (`ft.m0repro.dacc.es`)" instead of "run variation".
- Figure 4: English filled, Spanish its own shape, hollow only for Swahili; Swahili with a cross or dagger in the plot; "%" on the AR accuracy labels. The caption is already written for the current figure (English also hollow, Swahili named by grey and dagger); revert the "(also hollow)" if the markers change.

## Open for the human author
- P4: confirm the numbers (tier 0 against tier 2, mean absolute paired difference) and register them as keys, or replace the sentence by a pointer to Appendix A. Under the plan's proposed rule P4 comes out against the plan.
- Competence: register `nld.corr.acc.nine` (and ideally the nine-language correlation with token cost without Telugu and Swahili, and with Swahili's uncut outputs), or drop the sentence.
- Spearman has no interval; the Fisher interval of the Pearson value is the only one available.
- Fayyaz comparison (cut): keep or move to Appendix F.
- Other sections: Introduction ("saves fewer forward passes" to "a smaller share of"; "7,206 Spanish prompts"; "against M1"; "nine of the ten"), Conclusion ("nine of the ten"), Limitations 5 ("run variation"), Limitations 9 ("the only wall-clock pilot"), Appendix G ("6.1 million tokens of Section 7"; the active set of the PARD-branch loss; Fu et al. section 3.3 is missing from `bib/group1-reading.md`).
- No human has reviewed any statement above; the reviewers' recomputations (+0.96, -0.65, 1.5 against 1.8) are exploratory.
