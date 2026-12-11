# Round 2 response: Abstract and Section 1

Files: `sections/00-abstract.tex`, `sections/01-introduction.tex` (Figure 1 caption inside). No human has reviewed this text.
Checks: `keys_used.py --values` shows 0 missing keys in both files (abstract 15 keys, introduction 37).

## Length

- Abstract: 200 rendered words before (202 by the checker), 199 rendered now (each `\N{..}` one word, an interval one word, `\fdv` two, `Spanish--English` one). The checker prints 216 for the new file because it counts commands' arguments; the rendered count is the limit.
- Introduction: 811 words by `keys_used.py` before, 811 now (caption included).

## ARR reviewer

- M1 (threshold null missing from the abstract): done. Abstract gives `t37thr.pooled.*` in the same sentence as +7.75, with 1.59 tokens per pass. Introduction: same, with 3.53 at k = 4, "Four is a stress test", and the margin.
- M2 (order inferred from a share fixed by the rule): done. The 98.8% is gone from both files. Abstract and introduction give the k = 1 measurement (17.8% of multi-token words hold 60.8% of the breaks), the 46.6% that remains under the rule ("order accounts for part of them"), and "hypothesis".
- m1 (+4.5 crosses machines): done in the introduction (placebo contrast +7.0 [-1.0, +14.5], "on one machine"). The abstract gives no accuracy number, only "without detectable accuracy change" after the placebo contrast.
- m2 (one range): done. Abstract and introduction use `gap.fdl2r.extra` to `decomp.mgsm.gl2r` (guide item 9). "Present with one token per step" kept in the abstract because the range is L2R; the introduction heading says it.
- m3: partly. "PARD adds +1.5 [-2.0, +5.5]" is in. "+15.0 was planned after the PARD gap was known" was in the first rewrite and cut for length.
- m4 ("registered" for the fine-tune): done ("neither planned check passes").
- m5 (PARD "several tokens", near 0.17): partly. The PARD minus Qwen difference with interval is in (+0.25 [+0.18, +0.33]); L2R's difference is given too. The starting point 2.53 and PARD's 1.45 tokens per pass are not given (no words).
- m6 ("predicted word", 0.3%): done for "predicted word" in both files; the 0.3% is not given.
- m7 (conversion reading): done. "With fixed weights" opens both statements about the second model.
- m8 (naming): done for "Qwen2.5-7B-Instruct" (introduction names the AR model) and "fewer items" (removed). The Fayyaz sentence was cut (see Cut), so "dLLMs" no longer appears there.
- m9 (Figure 1): done. Caption now says the two pieces are committed together, without seeing each other, into the two positions left between tokens committed a pass earlier (matches `reveal_fwd` in `generated/fig1_example.json`: neighbours at 16, pieces at 17), and that the L2R row is PARD at tau = 1.0 (from the round-1 appendix note; I did not re-check the run name).
- Consistency, order wording: done. Abstract: "which we hypothesize is a second mechanism". Introduction: "a hypothesis".

## Evidence reviewer

- N1 (MAJOR, abstract reads the remaining breaks as order): done, as above. I used the guide's item 6 wording and not the reviewer's 32.4 against 10.2 version, to stay in the length.
- N2 (MAJOR, NLD "no detectable change" holds on MGSM only): done. "On MGSM" in abstract and introduction. The FLORES+ rows (-16.0 against +1.7, first-line scorer, no rescoring) are not in the introduction; guide item 10 assigns them to Section 7 and the conclusion/abstract only need "on MGSM". See Open 1.
- N3: partly. Interval for PARD against Qwen is in the introduction. The two-machine clause is reduced to "on one machine" on the placebo contrast; the standalone sentence was cut.
- N4 (one range, "present with one token per step" redundant): range done; the phrase kept in the abstract (see m2).
- N5: done ("At two tokens per step", "one predicted word" in the abstract; same-machine placebo contrast in the introduction).
- N6: partly. "(exploratory)" and 1.59 / 3.53 tokens per pass in the introduction. English Threshold tokens per pass not given.
- N7 (Telugu at floor): the introduction says "eight of the nine other languages", as guide item 11 words it. It does not say Telugu is set aside; see Open 3.
- N8: "at a fixed threshold" was cut for length; "registered check" replaced by "planned check". Not fully done.
- N9 (Figure 1 caption): done (see m9).
- N10: "every masked position of the current block" done. "Rebuild each number" removed with the whole release sentence (see Cut).
- Cross-section BLOCKER ("frozen preregistration" in Sections 3, 4 and Table 3): not my files. The introduction and abstract do not use the term; they say "registered plans" and "fixed before the main runs".
- Cross-section MINOR (table37.csv labels the pooled row "Yes" with `exploratory = false`): not my files.
- Response items 1 and 9 of round 1 reported edits that were not in the text: now the abstract does not say "exploratory" for the main contrast (it says "fixed before the main runs", the guide's short form); the introduction does ("exploratory until the detector is validated").

## Newcomer reviewer

- N1 (finding 1 contradicts the same-step mechanism): done. "where no two pieces of a word are committed together" and Qwen's 0.17 and 0.24 as the detector's false-alarm reference. The link to order is in finding 2.
- N2: done (see ARR M2).
- N3: done. Stress test, threshold rule with 1.59 against 3.53 tokens per pass, the contrast inside the margin; the abstract has it too.
- N4: partly. The gap is given (+18.5, English minus Spanish), PARD adds +1.5 [-2.0, +5.5], "so most of it is not a cost of parallel commits", then both extractor-based excess values with intervals.
- N5: done (one range).
- N6 (premise 33.4% against 5.9% in the abstract): not done, no words. The introduction has it.
- N7: done (same-machine placebo contrast).
- N8: partly. Abstract does not say "exploratory"; the fine-tune says "planned".
- N9: partly. The multipliers (4.48 and 4.28) are given and "similar factor" kept in the abstract. The ratio of ratios is not given. Outcome name: abstract defines "malformed words (breaks)" and uses "breaks" after; the introduction uses "word breaks" and "breaks".
- N10: done (caption).
- Terms still undefined for a newcomer: "placebo boundary", "predicted word", "threshold rule", "confidence order", the two extractors. Not done (length). "The margin" is defined inline ("one break per 100 words").

## Cut

From the introduction: the Fayyaz sentence; the standalone Makarov and Hou sentence (now one clause of the third paragraph, no longer a contribution claim) and "Spanish, word form and the grouping contrasts are new"; the count-matched control contrast (-3.58); the 98.8% clause; the registered FLORES+ test of PARD against L2R and the PARD excess over English (+0.33); the Spanish MGSM accuracy at k = 4; "which we run in eleven languages"; the NLD-3B FLORES+ sentence; "planned after the PARD accuracy was known"; "at a fixed threshold"; the machine sentence; the release sentence; "counted from the first pass of the window" in the caption.
From the abstract: the "near the AR level" wording for both frontier planners (replaced by the L2R and PARD readings of guide item 7), "Four tokens ... multiply" kept but shortened.

## TODO keys

None.

## Open for the human author

1. NLD-3B on FLORES+ into Spanish (PARD minus AR mode -16.0 [-17.7, -14.4] chrF++, English +1.7) is not in the introduction or abstract. If you want it in the introduction (about 25 words), cut the fine-tune sentence's second half.
2. Figure 1 uses NLD-3B while finding 1 is about Fast-dLLM v2 (open since round 1).
3. "Eight of the nine other languages" in the introduction does not say why nine and not ten (Telugu at floor). Section 7 and Figure 4 must say it.
4. The release statement is removed. Decide what is released (`items.csv` is gitignored) and put one sentence in the introduction or in a footnote.
5. Abstract: "a contrast fixed before the main runs" does not carry "exploratory". The guide's short form was kept for length. Section 4 and the conclusion carry the label.
6. Abstract and introduction say L2R is "at the AR level" (point estimate +0.05, interval [-0.03, +0.13] contains zero); the interval does not exclude a small excess.
