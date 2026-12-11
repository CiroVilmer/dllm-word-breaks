# Response, Abstract and Section 1 (Introduction, Figure 1 caption)

Files: `sections/00-abstract.tex`, `sections/01-introduction.tex`. Title unchanged.
Checks run: `analysis/keys_used.py` (no missing key), `analysis/check.py` (3,962 entries, 0 problems), full build (compiles).
No human has reviewed this text.

## Length

- Abstract: 204 words before (checker count). Now 200 by the checker and 198 rendered (keys replaced by their values, "Fast-dLLM v2" counted as two words). The limit of 200 holds under both counts.
- Introduction: 634 words before, 795 after (checker count, caption included): +25%, above the +10% allowed.
  Reason: the guide requires, in one place, the step mechanics, the two facts of RQ1, the fixed-k caveat, the registration status, the same-machine contrasts, the order measurements, the PARD/L2R/Qwen numbers, credit to Makarov and Hou, the widening with both extractors, the NLD-3B change, Swahili, and the fine-tune checks. The three contributions now take about 330 words against about 240 before (not tighter, which the task asked for). I cut the old paragraph that restated the related work, the release sentence, and every detail that a later section carries. If the lead needs the 10%, the cheapest cuts, in order, are: the Fayyaz sentence (about 20 words), the "remaining Spanish excess" clause of item 2 (about 14), the order measurement clause of item 2 (about 20), the Swahili clause of item 3 (about 12).

## Items of A.1 (BLOCKER and MAJOR)

1. X1 registration (B): done. Abstract: "fixed before the main runs and exploratory until validation". Intro: "We fixed this contrast before the main runs, and its label is exploratory until the detector is validated", plus "analyses outside the registered plans are exploratory (Appendix A)". The abstract and intro never say "registered in advance" or "survives its test". Item 3 of the intro still says "registered check" for the fine-tune; see Open for the human author 3.
2. X5 Swahili (B): done in the intro (item 3: "nine of the ten other languages, not in Swahili, where most outputs reach the length cap"). The abstract says "nine of ten other languages save fewer forward passes than English", which implies the exception without naming Swahili (no room).
3. "evidence on their decoders comes from English" (B): done. Abstract: "evidence on planners and words comes from English". Intro: "The evidence on this failure is in English (Xu and Cai; Lee and Choi)", which is the narrower claim the reviewers accept.
4. "That independence is harmless ..." (B): done. Rewritten as "which can corrupt any span and, inside a word, leave a string that is not a word". I did not add the Hersche et al. sentence (cut for length; Section 2 cites it).
5. X9 and X3 in item 2 (B): done. Heading "Same-word commits explain part of it, and the frontier brings it near the AR level". The order mechanism is "we read this as a second mechanism, a hypothesis", after the measurements (`mech.opw.es.breaks.notco.share`, `order.k1.es.breaks.out.share`).
6. X8 (B): done. Item 3: "so most of the gap is not a cost of parallel commits". No "lies in the model", no "ruled out". The sentence says what L2R is (one token per pass) and compares with Qwen.
7. X7 and X2 in the fine-tune sentence (B): partly done. Done: data ("7,206 Spanish prompts with the model's own AR answers"), pilot, English also rises ("in Spanish and in English"), the two registered verdicts ("a loss of Spanish quality and forgetting in English are not ruled out"). Not done, for length, and kept in Section 7: chrF++ -0.59, tau fixed at 0.9, M1 at scale 1.3, three epochs, the numbers 2.27 to 3.08.
8. Abstract "matches in eleven languages" (B): done differently, as the guide says. Abstract and intro say "no detectable change of its gap between AR and diffusion modes" (the intro does not give the interval -0.5 [-6.0, +5.5] for length; it is in Section 6). No "joint training" claim, no count of languages.
9. "removes the rest and keeps its parallelism" (M): done. PARD (0.42, parallel) and L2R (0.21, one token per step) are separate, with Qwen 0.17 and the PARD excess +0.33 [+0.27, +0.40]. The cross-machine caveat is stated in one clause ("these cells ran on another machine than the confidence cells"). The abstract omits the caveat (no room).
10. "removes about half" (M): done. Replaced by the same-machine contrasts at two tokens per step (`armsb.opw.*`, `armrp.opw.*`) with intervals.
11. Placebo "removes none" (M): done. The placebo contrast is given with its estimate and interval; the text no longer says "removes none".
12. "repairing word form does not restore accuracy" (M): done. Replaced by "with no detectable change in MGSM accuracy (+4.5 [-2.5, +11.5])" attached to the one-per-word rule only. I removed the clause about PARD raising accuracy (+11.5 [+3.5, +19.5] over Threshold, cross-machine) at the last edit for length; it is in Section 5. Say if you want it back.
13. Converted-model gap scope (M): done for MGSM and both extractors ("+10.0 [+1.5, +18.5] with a final-answer extractor (exploratory) and +15.0 [+6.5, +23.5] with the standard one"). Not done: IFEval and FLORES+ caveats and Su et al. in the intro (length). The abstract says "on a math benchmark" and "by answer extractor".
14. "33.4% of words" (M): done ("With the Qwen2.5 tokenizer"; points to Table 2).
15. "three benchmarks with three models" (M): done. The main model is named; the others "add comparisons on fewer items". Not done: "two other models show the same sign (descriptive)" (length; Section 4 has it).
16. "tokens committed together are more often pieces of one word" (M): done. Now an expectation ("so we expect more word breaks ... in Spanish"). Not measured; B44 (`cooc.*`) still unregistered.
17. Fig. 1 selected example (M): done in the caption ("an example picked by a search rule, not a rate").
18. X13 (M): done. "Our word-break detector and answer extractors have no human validation yet." The abstract ends with the same sentence.
19. Release sentence (M): partly done. The intro now says "We release the code and the scripts that rebuild each number, table and figure", without "per-item results" (gitignored). The abstract no longer has a release sentence. See Open 2.
20. X14 credit (M): partly done. Credited: Hou and Kwok (PARD, named in item 2 and cited), Makarov et al. (the frontier result in English), Xu and Cai, Lee and Choi (evidence in English), Fayyaz. Dropped "without an AR control" as a criticism ("without holding quality fixed" only). Not done: "same two models" for Makarov, CoDiLA, Su et al., DUS, the Xu and Cai result for Fast-dLLM v2 (Section 2 holds them; length). The novelty statement is "Spanish, word form and the grouping contrasts are new".
21. l.5 citations (M): done. LLaDA and Dream removed from the cost sentence; `wu2025fastdllm`, `fu2026nemotron` for multi-token commits; `wu2025fastdllmv2` for the speedup. I did not state the 2.6 times figure (no `lit.*` key for it).
22. Per-multi-token fragility (M): not done (length; the denominator is disputed, D3; Section 4 reports it).
23. X15 (M): partly done. The threshold contrast (+0.16 [-0.20, +0.49], inside the margin) follows finding 1. Not in the intro: Spanish MGSM accuracy 12.0% at k = 4; passes per word.
24. Intervals promised at l.20 (M): done for -4.73, -3.58, +4.5, +7.75, +0.16, +10.0, +15.0 and +0.33. The intro no longer promises intervals in general. Not given: 1.76 tokens per pass (removed), 2.27 to 3.08.
25. "Autoregressive language models write one token per forward pass" (m): done in another way (the first sentence defines AR as the contrast with dLLMs).
26. Wall-clock sentence (m): not done (length). Section 7 and Appendix D carry it.
27. Step mechanics (m): done in the second paragraph (masked positions, a prediction for each, the planner commits some, committed tokens keep their positions). "Planner" and "commit" are defined there. Why planner versus model: the third paragraph names both ("from the planner and how much from the model"). Not done: moving "one can be repaired without the other" here.
28. Terms defined before use (m): planner, commit, word break, frontier ("the leftmost masked position, the frontier"), AR, answer extractor (named, not defined). Not defined in the intro: placebo boundary and pace control (Section 5), confidence order (used in item 1; Table 1 and Section 2 define it), Threshold. No slogans or triads remain, except the three item headings, which are short statements of the contribution. Table 1 is not cited from the intro (it is a Section 2 table).
29. Two rises before +7.75 (m): partly done. The intro gives the two rates at k = 1 and says both are multiplied by a similar factor; it does not print +8.21 and +0.46 or the factors 4.48 and 4.28 (length).
30. Fig. 1 fixes (m): see Table and figure requests.

## Items of A.0 that touch this section

X1, X2, X3, X5, X7, X8, X9, X14, X15: handled above. X4: no "joint training" wording anywhere. X6: the grouping contrasts are same-machine and say so; the frontier cells carry the machine clause. X13: extractors named. X11, X12, X10: not in this section.

## Table and figure requests

Figure 1 (`analysis/figures.py`, `fig_example`; another agent is changing it). The caption I wrote assumes this version:
1. Every token of the window shows the forward pass that committed it, context tokens included, with the same numbering in both rows. The caption says "Each token shows the forward pass that committed it" and uses no pass number, so it holds whether the figure prints absolute numbers or numbers relative to the first piece. Values in `generated/fig1_example.json` (`reveal_fwd`): Top-k: " un" 13, " menor" 12, " sea" 16, " sanc" 17, "ada" 17, " con" 16, " una" 14, " mult" 16. L2R: " un" 37, " menor" 38, " sea" 39, " sanc" 40, "ion" 41, "ada" 42, " con" 43, " una" 44, " mult" 45. The caption claim "after the tokens on both sides" rests on " sea" and " con" at 16, one pass before 17.
2. Show that two positions are left between " sea" and " con" in the top row (for example a bracket over the two boxes), since the caption says "two positions remain for a word of three tokens".
3. Panel title "Top-$k$, $k = 4$: any masked position of the block, by confidence"; "L2R: one token per pass at the leftmost masked position" (the current "at the frontier" is not defined on page 1; the intro defines "frontier" only in item 2).
4. Wider window (do not start at " un menor sea", where the correct row reads as a gender error) or end the window after " con una multa"; the top row's last token " mult" is followed by " de" in the trace, which looks like a second break and the detector would not count it (" mult" is one token). The caption is silent on this; a crop that stops after " con" avoids the question.
5. Grayscale-safe fill for the in-word tokens (hatching or a darker fill); larger token text; closer panels (the old figure had about 40% empty height); float to page 1 (put the figure environment first in the source).
6. Run the word-break detector on "sancada" once, or keep "non-word" (absent from the Spanish Hunspell dictionary, verified by the evidence reviewer). The example came from a lexicon proxy in `fig1_example.py`, not from the detector.
Table 2 (`tab-models`): the intro cites it for 33.4% and 5.9%. Its caption already states the tokenizer.

## For the appendix

- Fig. 1 note: the bottom row is the PARD run at tau 1.0 (`nemo-a-flores-...-ptau1.0-b32-s0`), which is L2R by construction (confidence > 1.0 never holds, so the leftmost candidate is taken). The top row is the k = 4 run of the same item (`flores-es-0265`). The example is the top candidate of `fig1_example.rank_key` and the Top-k output of this item has other broken words ("violent vendidosidos", "marc", "mult de").
- Why Fig. 1 uses NLD-3B and not Fast-dLLM v2 (see Open 1).

## TODO keys

None. Every number in both files is an existing key (`keys_used.py`: 0 missing).
Keys that would help but do not exist: a key for the 2.6 times speedup of Fast-dLLM v2 (`lit.fdv2.speedup`), and the two rises of Section 4 as separate keys exist already (`t37.pooled.rise.es`, `.en`) but I did not use them.

## Open for the human author

1. Fig. 1 uses NLD-3B while the first finding is about Fast-dLLM v2. Redraw from a Fast-dLLM v2 case selected by the same rule, or keep NLD-3B and say why in the caption or the appendix.
2. Release statement: `items.csv` and `runs/` are gitignored, so "per-item results" is not released today. The intro and abstract no longer promise them. Decide what is released and whether the link is anonymized.
3. The intro calls the two fine-tune checks "registered" (the guide's wording). The ft-es preregistration file is "draft, not frozen" and Section 7 says "a protocol written before the evaluation and never frozen". If you prefer "planned", change one word in item 3.
4. Length: the intro is +25% (see Length). Decide which of the optional cuts to take, or accept the overflow.
5. The abstract no longer mentions the fine-tune (no room under 200 words; reviewers 1a and 1n also dropped it) nor Swahili by name. Say if the fine-tune should return at the cost of another sentence.
6. The abstract's "no detectable accuracy change" for one-per-word uses the contrast against plain Top-k, which crosses machines. Only the word-break contrasts quoted there are same-machine.
