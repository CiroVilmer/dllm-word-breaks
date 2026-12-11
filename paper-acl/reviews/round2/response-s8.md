# Response, round 2: Section 8 (Conclusion) and Limitations

Files: `sections/08-conclusion.tex` (292 words before, 292 after, by `keys_used.py`), `sections/09-limitations.tex` (491 before, 491 after). `keys_used.py --values` reports no missing keys. Every limitation key appears in sections 1 to 7 or the appendix, except where marked "(Appendix X)" in the text: `t37tau2.pooled.est` (Appendix B), `r3.token.es` (grouping appendix), `clock.*` (batch appendix), `wb.mgsm.*` (Appendix `app:bench`, Table 15).

## Conclusion (ARR and newcomer reviews)

| Item | Status |
|---|---|
| Newcomer M1 / ARR "opening": say what the numbers add up to | Done. Opens with the newcomer sentence (confidence order gives the Spanish excess at one token per step; four tokens per step add to it in absolute terms; Threshold at tau = 0.9 does not). Result first in every paragraph. |
| ARR N2 (order reading vs 46.6%) | Done. States 46.6% under One-per-word against 60.8% at one token per step, "part of the remaining breaks", hypothesis. The 98.8% "no co-committed pieces" figure is gone (guide item 6: it is a manipulation check). |
| ARR N3 / guide item 7-8 (relative factor) | Done. `rel.pooled.k4k1.ratio` with its interval beside the +7.75 contrast. |
| ARR N4, M4 / guide item 8 (Threshold at one tau) | Done. "at tau = 0.9", 1.59 against 3.53 tokens per pass, +0.16 with its interval, in the same sentence as +7.75. One-tau limit restored (Limitation 2). |
| ARR N5, newcomer minor (practice 3 not matched) | Done, kept rather than dropped. Compares MGSM only: break rates (`wb.mgsm.pard.es`, `wb.mgsm.thr.es`) at `tpf.mgsm.*` 1.76 and 1.71, with "different machines" and a pointer to Appendix `app:bench`. Also added to Limitation 6. |
| ARR N6, newcomer M3, evidence m2 / guide item 11 | Done. "eight of the nine other languages with usable outputs ... (point estimates)". Swahili clause moved out (see Cut); Section 7 should carry it. |
| ARR N7, newcomer M2, evidence m3 / guide item 9 (one range) | Done. `gap.fdl2r.extra` to `decomp.mgsm.gl2r` (+10.0 to +15.0), "over two extractors"; PARD's values not given. Same range in Limitation 4. |
| Guide item 6 (order as part of what remains) | Done. |
| Guide item 7 (L2R at AR level, PARD above) | Done with `wb.pooled.l2r.vsqwen.es.ci` (contains zero) and `wb.pooled.pard.vsqwen.es.ci` (above zero). |
| Guide item 10 ("on MGSM" for NLD-3B) | Done: gap change sentence is in an MGSM context ("On MGSM ..."). The FLORES+ Spanish result of item 10 belongs to Section 7, not here. |
| Newcomer minor: split FD widening from NLD change | Done in the same sentence pair with a semicolon and "with weights fixed". Not a separate sentence (length). |
| Newcomer minor: practice 1 circular | Done: "English shows few breaks". |
| Evidence m1 (-4.73 lacks interval/status) | Partly. Status and setting given ("exploratory, k = 2"); interval not given, for length. |
| ARR N7: "predicted", MGSM and IFEval in s3 | Not done (length). |
| ARR "three numbers appear in no main section" | Done for the conclusion: +8.12, 86.7%, clock values are only in Limitations, each with an appendix pointer. The conclusion uses only numbers of sections 3 to 7 or Appendix `app:bench` (marked). |
| Abstract l.5 "exploratory" | Not in my files. For the lead. |

## Limitations

| Item | Status |
|---|---|
| ARR N1 BLOCKER, newcomer, evidence: stricter threshold does not bound false alarms | Done. "The AR model's rates bound false alarms on fluent text only and say nothing about recall; a stricter frequency threshold moves the contrast to +8.12 (Appendix B)." |
| Limitation 5 (guide item 12; evidence M1; ARR N7 generalises from one pair) | Done: "Two runs of one model and decoder, made under different code revisions and batch composition, differ by -2.0 points ..., so two-point differences may be run variation." |
| One threshold and one window (round 1 had it, round 2 found it cut) | Done, folded into Limitation 2 (one tau, one window per model, 8 positions for FD-v2). |
| Tokenization stays tied to the language (Section 2 newcomer N2) | Done in Limitation 3. The exposure/fragility split of Section 4 is not named (length). |
| ARR L4 (NLD-3B uses the final-answer extractor alone) | Done. The 79.0 to 89.5 shift was cut for length. Range replaced by the one range (guide item 9). |
| ARR L6 (order effects, PARD against Threshold across machines) | Done in prose without numbers. |
| ARR N7 / newcomer: L7 names the quantity | Done: "L2R minus PARD in Spanish accuracy". |
| Newcomer: L8 One-per-word and Random-paced also ran at k = 4 | Done: "with only One-per-word and Random-paced at the registered k = 4". |
| Evidence m12 / ARR: L9 "only wall-clock comparison with an AR model" | Done; "pilot" dropped; batch size dropped for length. |
| Newcomer: opener "Two limits bear on the headline" | Not done (length). |
| ARR N7: add Section 5 order effect numbers (-2.13, +7.25, +8.50) to L6 | Not done as numbers (length); named as "the order effects of Section 5", which cover accuracy and word breaks. |

## Cut (to stay at the old word counts)

- Conclusion: the Swahili length-cap clause (now "eight of the nine ... (point estimates)"); the Fayyaz et al. credit in practice 1 (Sections 2 and 7 cite them); the 2.36-against-0.14 comparison remains but the "(final-answer extractor)" and "(standard)" labels of the range; the 17.8% exposure share of out-of-order words; the sentence that one-per-word breaks "fall on words with no pieces committed together" (a manipulation check, guide item 6).
- Limitations: the extractor shift 79.0 to 89.5; "the eleven-language analysis has no word-form outcome"; the numbers +7.25, +8.50; "so none shows equality"; the 86.7 context "(prediction)" wording trimmed; headings shortened.

## Open for the human author

1. Section 7 should now carry the Swahili clause and the "eight of nine, point estimates" wording, or the conclusion sentence is unexplained.
2. The Fayyaz et al. credit left the conclusion; restore it if the page budget allows.
3. Appendix reviewer's points are not in my files: B1 "sancada" example, App A slips, App C "batch size, not batch composition" heading, orphan appendices C, F, G, H, stale pointers in App G, anonymity of registry notes ("Ciro's VM").
4. `gap.fdl2r.extra` and `gap.nldpard.*` are pending H5; the conclusion range and Limitation 4 depend on them.
5. Practice 3 compares one benchmark on two machines. If the human wants it removable, drop its last sentence of the Conclusion and the "PARD against Threshold" clause of Limitation 6 together.

## Table and figure requests, appendix, TODO keys

None. No TODO keys.
