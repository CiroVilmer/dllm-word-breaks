# Round 2: Abstract and Section 1. Role: Newcomer

## Summary

1. Page 1 now defines a step, the planner and the Spanish premise, and the two misleading sentences of round 1 are gone.
2. The caveats bury the result. Finding 1 opens with Spanish breaks at one token per step, where the same-step mechanism just introduced cannot act, and no sentence explains them.
3. The evidence for order lacks a comparison point. The 98.8% follows from the rule itself, and the 60.8% needs its 17.8% base rate (Sec. 5).
4. Finding 3's "so" does not follow from the numbers beside it. The abstract gives "+10.0 to +15.0", the Conclusion and Limitations "+10.0 to +16.5".
5. Closure: 8 closed, 8 partly, 0 not closed. Five new MAJOR problems, each fixable with text from Sections 4–6.

## Closure of round-1 items (round 1 had no labels; summary points treated as MAJOR)

Closed:
- "repairing word form does not restore accuracy" (+4.5 now belongs to one-per-word only);
- 1.76 against Fig. 1 ("PARD, which commits several tokens per step");
- overstrong wording;
- pace control added;
- the order mechanism is now worded "a hypothesis";
- the fine-tune is no longer read as Spanish-only ("in Spanish and in English");
- the 33.4% is now scoped to the Qwen2.5 tokenizer;
- "harmless" is gone.

| Partly closed | What is still missing |
|---|---|
| Step mechanics | That a committed token is never revised ("which keep their positions" is there) |
| Terms | Still undefined: placebo boundary, pace control, "predicted word", threshold rule, "the margin", the two extractors |
| Figure 1 | Pass numbers, bracket, titles, grey fill, selection note and reading are added. The masked state, the crop "un menor sea … mult", the reason for NLD-3B and the page-1 float are not |
| Intervals | NLD-3B [−6.0, +5.5]; the fine-tune |
| Status per finding | Finding 2 is all exploratory (Sec. 5 l.15) and not tagged. "Registered check" contradicts "never frozen" (Sec. 7, Lim. 11) |
| k = 4 probe | +0.16 is given, but not what it means (N3) |
| Why an AR control | "Qwen2.5-7B its control": it does not say for what |
| +10/+15 status | Fixed in the intro; the abstract is still wrong (N5) |

## New problems

**N1 (MAJOR).** Finding 1: "At one token per step … breaks 2.36 Spanish words per 100 against 0.14". The text just blamed same-step commits, so this reads as a contradiction. Fix: "At one token per step, where no two pieces are committed together, it already breaks 2.36 … (AR source model: 0.17 and 0.24, the detector's false-alarm level); finding 2 links this to commit order."

**N2 (MAJOR).** Finding 2, "98.8% fall on words with no pieces committed together", and the abstract's "which we read as an effect of commit order". Under one-per-word only 0.3% of multi-token words are co-committed (`mech.opw.es.cocommit.share`), so 98.8% is what the rule guarantees and says nothing about order. Fix: "At one token per step, words committed out of order are 17.8% of Spanish multi-token words but hold 60.8% of the breaks (28.5 against 4.0 per 100; exploratory, a hypothesis)." In the abstract, give 28.5 against 4.0 or drop the sentence.

**N3 (MAJOR).** Finding 1's last sentence gives "+0.16 … inside the margin" without a reading, and without saying that the threshold rule commits about 1.6 tokens per pass, against 3.5 at k = 4. The abstract has no caveat, so a reader concludes that deployed decoding breaks four times more Spanish words. The point is buried in Sec. 5 l.103: "parallelism adds little". Fix: "k = 4 is a stress test (Spanish MGSM 12.0%); the model's own threshold rule commits about 1.6 tokens per pass, and there the difference is +0.16 [−0.20, +0.49], inside our margin." Add eight words of the same to the abstract.

**N4 (MAJOR).** Finding 3: "+15.0 with the standard one, so most of the gap is not a cost of parallel commits". Both numbers compare against Qwen, not one token against parallel decoding, and the gap itself is never given. Fix: "With L2R the MGSM gap is 18.5 points and PARD adds +1.5 [−2.0, +5.5], so most of it is not a cost of parallel commits; it is wider than Qwen2.5-7B's by +15.0 [+6.5, +23.5] (standard extractor) and +10.0 [+1.5, +18.5] (final-answer)."

**N5 (MAJOR, consistency).** The abstract says "+10.0 to +15.0 points wider", while the Conclusion l.10 and Limitation 4 say "+10.0 to +16.5". Fix: "10.0 to 16.5 points wider across extractors and planners, and still wider with one token per step."

**N6 (MINOR).** The abstract lost the premise (33.4% against 5.9%). Restore it with the words freed by N2.

**N7 (MINOR).** "No detectable change in accuracy" follows the placebo contrast, but +4.5 is against plain Top-k, on the other machine. Response item 9 claims a machine clause that the text lacks.

**N8 (MINOR).** The abstract never says "exploratory" (response item 1 says it does). Sec. 6 l.20 calls +15.0 "registered", but Table 4 does not dagger it. For the fine-tune, say "planned".

**N9 (MINOR).**
- Rewrite "not detectably in relative terms" as "the multipliers, 4.48 and 4.28, do not differ detectably".
- Use one name for the outcome: malformed words, word breaks or word form.
- The Conclusion and Lim. 2 call +0.16 "the rise"; it is a difference of rises.

**N10 (MINOR).** The intro cites Figure 1 for same-step commits, but its caption explains order. Fix: "Top-k commits 'con' one pass earlier, leaving two positions for three tokens."

## Proposed opening

> Diffusion language models (dLLMs) write several tokens per forward pass, and tokens written in one pass do not see each other; we ask what this does to Spanish, whose words a tokenizer splits far more often than English ones. With Fast-dLLM v2, Spanish gets more non-words than English already at one token per pass, and forcing four per pass widens the difference; a planner that writes from the leftmost unfinished position, still several tokens per pass, brings Spanish close to the AR model it came from. The Spanish–English accuracy gap on MGSM does not close with it: it is there at one token per pass, and wider than in that AR model.

## Consistency

All other shared values match across the abstract, intro, Sections 4–7, Conclusion and Limitations: 2.36/0.14, +7.75, −4.73, 0.42/0.21/0.17, −0.5 and Swahili.

Would cut: the 98.8% clause. Would move to P3: the pace control and Makarov/Hou.
