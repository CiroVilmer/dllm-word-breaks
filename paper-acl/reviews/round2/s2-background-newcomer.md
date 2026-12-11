# Section 2 (Background and Related Work): Newcomer review, round 2

**Summary**
1. Much easier to follow: the four planners are defined in the text, and a worked example covers them.
2. Round-1 items: 4 closed, 7 partly closed, 3 not closed. Most of the open ones are vocabulary.
3. The additions bury two points: "only English evidence" in a ten-sentence Failures paragraph, and Makarov et al. in sentence six of eight.
4. Two new MAJOR problems: "keeps the speed" (L57), and the tokenization confound is missing from the Limitations.
5. Proposals: the opening in §3, and a worked example in which PARD differs from L2R.

`L<n>` = line of `02-background.txt`. Round 1 had no severity labels, so the table checks every item that review named.

## 1. Closure of round-1 items

| # | Item | Status | Evidence |
|---|---|---|---|
| 1 | Top-k and Threshold defined, with the fallback | closed | L17 "and the most confident one when none does" |
| 2 | Frontier singular; prefix property | partly | L18 "the leftmost masked position"; no-hole property not stated |
| 3 | Expand L2R and PARD; role of L2R | partly | L19 gives the role; abbreviations not expanded; N5 |
| 4 | Failure example; Figure 1 pointer | partly | L40 "New City"; no Figure 1 pointer |
| 5 | Foreshadow the order mechanism (as a hypothesis) | not closed | L51–59 discuss accuracy only |
| 6 | Define Makarov's effects and window; "square" | partly | L58 adds points and window; effects undefined; L59 "square" |
| 7 | Unit of the 25.63% | closed | L45 "of the outputs of a benchmark" |
| 8 | Fayyaz et al.: model; "20 of 25" | partly | L63 lacks "space-delimited" (Section 7 L46 has it) |
| 9 | "every planner in this paper" | closed | L14 "the four planners of our main comparison" |
| 10 | One vocabulary for the two choices; Table 1 | not closed | Table 1 unchanged (N3) |
| 11 | Worked example | partly | L21; PARD = L2R in it (N4) |
| 12 | English-only refrain | closed | Three short, specific mentions |
| 13 | Fertility vs. the share of multi-token words | not closed | L62; "fertility" never used again |
| 14 | Small terms | partly | "denoise" (L8), "the sampler's own likelihood" (L69) remain |

## 2. New problems

**N1 MAJOR. L57** "committing from the frontier keeps the speed." Makarov et al. measure tokens per forward pass (2.78 vs. 2.85 at window 8, `bib/round1-additions.md`), not time. Section 5 (L111) says "keeps most of the parallelism", and Limitation 9 says that passes are not time. Fix: "…keeps most of the tokens per forward pass."

**N2 MAJOR. L48** "tokenization stays tied to the language." This is true, but no Limitation says it. Fix: add to Limitation 3: "Language and tokenization vary together, so the Spanish excess cannot be assigned to multi-token words alone. Section 4's split into exposure and fragility is a partial check."

**N3 MINOR (the main obstacle to reading).** Table 1's rows read "Fixed / Adaptive", but Makarov's parallelism effect and Table 4 contrast one token per step with several. L53 also uses "adaptive" for order, while Section 5 and the Limitations use it for the threshold. Fixes:
- L58: "an order effect (frontier minus confidence, averaged over one and several tokens per step) of +5.3 points and a parallelism effect (several minus one, averaged over both orders) of −1.9" (Makarov Table 2 caption, group1 row 17).
- L53: "Choosing the order during decoding helps…".
- Table 1 caption: "τ is the confidence threshold. Table 4 crosses the columns with one token per step (Top-k at k = 1, L2R) against several (Threshold, PARD)."
- "L2R (one)" → "L2R (k = 1)".

**N4 MINOR. L21.** In the example PARD does no more than L2R. Use 0.95, 0.93, 0.60, 0.97: "Top-k with k = 2 commits the first and fourth, Threshold the first, second and fourth, L2R the first, and PARD the first and second, stopping at the third. Only confidence order leaves a masked position between committed ones." This also prepares Section 5's out-of-order mechanism.

**N5 MINOR. L20** "the frontier alone when none passes." What if the frontier fails and a later position passes? Hou and Kwok: "If this prefix is empty, it falls back to unmasking the leftmost masked position". Fix: "…when the frontier itself fails."

**N6 MINOR. L18** "the current window" is undefined, and Section 3 says sub-block. Fix: "the current window (a sub-block of 8 tokens for Fast-dLLM v2)". At L58, use Section 5's "a window of 8 tokens".

**N7 MINOR. L49** "placebo boundary, a pace control" are undefined, and the same rules go by "rules that filter" (L14), "position filters" and "grouping rules" (L49). Fix L14: "Section 5 adds grouping rules, which forbid some positions from sharing a step". Fix L49: "…tested against a placebo that shifts word starts one token right and a control that commits as many tokens at random."

**N8 MINOR. L57–59.** Put Makarov et al. first in the Order paragraph and split the 62-word sentence. "We repeat their square" reads as a replication, which Section 5 L108 does not claim → "We run their two-by-two design again in English…".

**N9 MINOR.**
- L71: "The two models we study" contradicts Section 3, which runs three dLLMs. Write "Our two converted dLLMs".
- L57: "NLD-3B" appears without expansion. At L10, write "Nemotron-Labs-Diffusion (we use NLD-3B)".
- L6: "a decoding rule" → "planner".
- #13, after L62: "we count words split into two or more tokens (Table 2); only these can have two pieces committed together."

## 3. Proposed opening

"A dLLM commits several tokens per forward pass, and a planner chooses which. Earlier work on English or code outputs finds that committing several tokens at once can break words \citep{xu2026subword,lee2026intenttriggered}, and that committing only from the leftmost masked position recovers most of the lost accuracy while keeping most of the tokens per pass \citep{hou2026pard,makarov2026frontier}. Whether this holds in a language whose words take more tokens, and how much of a dLLM's gap there comes from the planner rather than the weights, is open."

## 4. Consistency and cuts

The literature values match Sections 3 and 5, and the definitions of frontier and planner match the abstract and the introduction. The wording is what differs: N1, N6, N8, #8 and N2.

Cuts: reduce L41 to one clause, drop L56, and drop "fertility" at L62.
