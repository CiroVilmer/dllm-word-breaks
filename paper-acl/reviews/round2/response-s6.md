# Response, Section 6 (RQ3), round 2

File: `sections/06-rq3.tex`. Words (keys_used.py): 1176 before, 1173 after. No key is missing. No human has reviewed this revision.

## Per review item

### ARR (`s6-rq3-arr.md`)

| Item | Status | How |
|---|---|---|
| N1 BLOCKER, "analogue" | Done | The analogue of L2R to PARD is now NLD-3B's own L2R to PARD. No key holds that difference, so the paragraph gives the three gaps side by side (`gap.nldar/l2r/pard.gap`, with intervals) and states "we report no difference". AR to L2R (`gap.nldl2r.extra`) moves to the mask-context hypothesis as an indirect check on another model. |
| N2 MAJOR, FLORES+ share | Done | Dropped (see "Cut"). The FLORES+ paragraph carries no share. |
| N3 MAJOR, dagger | Partly | Text: "both registered estimates, but the registration was written after the PARD gap was known". Table: request below (generated file, not edited). |
| N4 MAJOR, extractor reading | Done | New paragraph "Under both extractors the extra gap is a Spanish loss": Spanish -11.0 and -14.0 with intervals below zero, English change contains zero and changes sign, so the size depends on the extractor through English. Replaces "We therefore do not compare...". |
| N5 MINOR wording | Done, except two | l. 9 rewritten as a sentence; "because MGSM alone" replaced by "as the registration expected"; the word-break contrast (l. 19) cut; "does not" now "rarely does (`\qwen` not scored)"; "not through the language of the answer"; "changes X% of the outputs"; "widening" replaced by "extra gap" except where it quotes the NLD-3B comparison ("detects no widening", "wider gap"); the preamble reading added ("comes from preambles"). Not done: none of these. |
| N6 MINOR, "close to the English ones" | Done | Now "lowers ... to 0.42 per 100 words, against 0.09 in English (unvalidated)". The standard-extractor columns print no signs: table request below. |
| N7 MINOR, GSM8K next-token baseline | Not done | The reading log has no GSM8K figure (84.1 vs 83.7) for Fast-dLLM v2 Table 1; it must be added to `bib/group1-reading.md` by someone who has read the table. Not cited here. |
| Consistency: range +10.0 to +15.0 vs +16.5 | Done in this section | The section gives the L2R range once: `gap.fdl2r.extra` (final) to `decomp.mgsm.gl2r` (standard), per guide item 9. Abstract, introduction, conclusion and Limitation 4 belong to other agents. |
| Limitation 4 "sign, not size" | Not done here | Not in this section. The section now says the size depends on the extractor through English. |
| Section 4 FLORES+ difference (first-line cut) | Not done here | Another section. This section holds the rescored values. |
| Limitation 6 machines | Done | One clause: "`\qwen`, `\ltr` and `\pard` ran on the same machine" (Section 3 lists the machines). |

### Evidence (`s6-rq3-evidence.md`)

| Item | Status | How |
|---|---|---|
| N1 MAJOR, share | Done | Dropped. |
| N2 MINOR, dagger | Partly | See ARR N3. Request: mark the standard-extractor extra gap of L2R with the dagger too. The registry status of `gap.fdl2r.std.extra` ("exploratory") and `decomp.mgsm.gl2r` ("measured") should be aligned by the lead. |
| N3 MINOR, analogue | Done | See ARR N1. The reviewer's NLD L2R to PARD recompute (+1.0 [-1.0, +3.0]) is not printed, because no key holds it. |
| N4 MINOR, power reason | Done | Reason removed. The sentence is "as the registration expected". |
| N5 MINOR, "small and uncertain" | Done | "Frontier parallelism adds up to +5.5 points at its interval's upper end, sign unresolved." The final-extractor share (0.23 [-0.08, 0.73]) has no key. |
| N6 MINOR | Done | See ARR N6. |
| N7 MINOR, "average" | Done | "the 7B average of Fast-dLLM v2 is not lower, and at 1.5B it leads on IFEval". |
| N8 MINOR, word-break label | Done by cut | The word-break contrast no longer appears in this section. |
| N9 MINOR | Partly | "the registered contrasts give" (rescored); Vu et al. "often answers in the wrong language". Not done: the citation of `wu2025fastdllmv2` for "Mask context". The reading logs do not say that attention is bidirectional inside a block, so I did not cite it. |
| N10 MINOR | Done | Range as above. The "sign, not size" rule belongs to Limitation 4. |
| N11 open item (178 pairs below the cap) | Not done | Needs a key (exploratory recompute, selection depends on the decoder). The token-cap sentence stays as a disclosure. |

### Newcomer (`s6-rq3-newcomer.md`)

| Item | Status | How |
|---|---|---|
| N1 BLOCKER, dagger | Partly | Text done; table request below. |
| N2 MAJOR, share | Done | Dropped. The FLORES+ contrasts are labelled "first-line" where they appear. |
| N3 MAJOR, `gap.fdvsnld.*` | Done | Sentence deleted, per the lead's brief. |
| N4 MAJOR, range | Done in this section | See ARR. |
| N5 MAJOR, buried result | Done | The paragraph opens with its result (heading and first sentence: the extra gap under L2R and what PARD adds). The FLORES+ contrasts moved to the last paragraph. The word-break contrast was cut. The disagreement counts were cut. I did not use the reviewer's opening sentence verbatim because it also holds the NLD-3B result, which has its own paragraph. |
| N6 MINOR | Done | "The extra gap under L2R bundles three changes that our design cannot separate: the converted weights, the diffusion objective and the block attention." The hypotheses paragraph uses the same three names (data, objective, mask context). |
| N7 MINOR | Done | See ARR N4. |
| N8 MINOR | Done | Mask-context claim added. |
| N9 MINOR | Done | See ARR N1. |
| N10 MINOR | Partly | Heading gives the reading; "translation line" defined inline; registered contrasts reported as unchanged. Not done: the pointer to an appendix example, since I found no such example in the appendix. |
| N11 MINOR | Done | See evidence N7. |
| N12 MINOR | Done | Heading uses "no detectable change ... on MGSM". |
| N13 MINOR | Partly | Table items go to the requests. Limitation 7 (L2R minus PARD, [-2.5, +5.0]) belongs to its section. The section writes "\ltr minus \pard". |
| 3b headline planner | Done | The Question frames L2R vs PARD; the result paragraph states the L2R extra gap first. |

## Guide items

- Item 9 (one range, both estimates registered): done (see above).
- Item 10 (FLORES+ NLD-3B paired differences): pointer only, "Section 7 reports the FLORES+ comparison of the modes". Section 7 as I found it does not yet report it (the other agent may add it). If it does not, delete that sentence.
- Item 14 (NLD-3B training): "an AR stage of 1,000 billion tokens and then a joint stage of 300 billion".
- Items 12 and 15 do not touch this section.

## Cut

- The FLORES+ share (`decomp.flores.share`), with its caveat (the denominator is the first-line extra gap that vanishes).
- The word-break contrast `q1wb.flores.*` (it repeats Section 5).
- The extractor disagreement counts (`extr.disagree.mgsm.*`) and "no human has labelled them". The table caption still says neither extractor is validated. They suit Limitation 4.
- "Only the gap of Qwen moves much with the extractor ..." (the table shows it).
- The sentence "The widening of Fast-dLLM v2 exceeds the change of NLD-3B by +13.5" and its keys (`gap.fdvsnld.*`).
- "We therefore do not compare the English scores" and "We find the widening on MGSM".
- "because MGSM alone has little power at two points".
- A repeat of the numbers in the first sentences of the control paragraph (merged into one accounting sentence).

## Table and figure requests

Table 5 (`tab:gap`, generated by `analysis/tables.py`):
1. Mark the standard-extractor extra gap of L2R (`gap.fdl2r.std.extra`) with the dagger as well as that of PARD, and write in the caption "except the two marked $\dagger$, registered; the PARD gap was known when the registration was written".
2. Print signs in the standard-extractor Gap column, as in the final-answer block (it reads "18.5" against "+18.5").
3. Caption: add that the NLD-3B L2R row is the like-for-like contrast with the PARD row, and that its extra gap is against the AR mode.
4. Place the table before the NLD-3B paragraph (it floats past the end of the section).
5. Registry: a key for NLD-3B L2R to PARD with its paired interval (the reviewers computed +1.0 [-1.0, +3.0]); if it exists, the NLD paragraph can state it.

## Open for the human author

1. Was the L2R cell run after the registration? The text says the PARD gap was known when the registration was written and calls both extra gaps registered estimates (guide item 9). The preregistration lists the decomposition under "Reported, not tested".
2. The paragraph pointing to Section 7 for the FLORES+ comparison across modes: keep or delete depending on Section 7.
3. Whether the first-line scorer should be replaced by the translation-line scorer in Sections 4 and 5 (the cut changes 31.2% of Spanish outputs at k = 4, per the ARR review).
4. The 178-pair recompute below the cap (evidence N11) needs a registered key before it enters the text.
5. Abstract, introduction, conclusion and Limitations 4 and 7 must adopt the range and the "Spanish loss" reading.
