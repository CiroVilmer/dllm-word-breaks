# Section 3 (Experimental Setup): Newcomer review, round 2

**Summary**
1. Much easier to follow: Table 2 says who ran what, and the word-break rule can be applied by hand.
2. Self-contradiction: l.80 says "frozen preregistration"; Appendix A says the file is a draft and no frozen version can be shown.
3. The caveats piled up in Statistics. A 70-word registration-history sentence with six undefined terms hides the decision rule.
4. Determinism gives only the reassuring replicate. It omits the 2-point NLD-3B rerun difference that Limitations cites.
5. Still undefined: "cell", "item", "the first experiment", "passes per answer".

## Closure of round-1 items

| # | Item | Status | Evidence |
|---|---|---|---|
| 1 | "Registered" defined, order of events, exploratory label | partly | l.82 "the registration makes that label exploratory"; l.81 "Before the main runs ... after the pilot we changed the metric". Not said: the plans are dated repository files, not a public registry (App. A only) |
| 2 | Design summary; three vs four models | closed | "Decoders run" column; l.5 "three dLLMs and one AR model" |
| 3 | Word-break definition | partly | Zipf 1.5; l.59 "because a one-token word cannot have two pieces committed together". Open: "cell" undefined; a repeat is never a break is unstated |
| 4 | Cost | partly | l.67 "no measure below is wall-clock time"; slogan gone. Open: "passes per answer" (Table 6) undefined |
| 5 | Determinism, machines, scope of intervals | closed | l.73-75; l.79 "not variation between runs or detector error" |
| 6 | Undefined terms | partly | Sub-block and margin fixed. "Item" has two senses (l.46 vs l.48); "the evaluation harness" unnamed |
| 7 | Caps, precision | closed | l.41, l.42 |
| 8 | Table 2 reading and NLD row | closed | Caption: "3.0 to 9.1 times as likely"; the row reads 20.0 / 6.7 |

Closed 4, partly 4, not closed 0.

## New problems

**N1. BLOCKER. "The frozen preregistration" (l.80; §4 l.24; Table 3 caption).** Appendix A, Table 7 shows the header "draft" and the approval line blank; deviation "Approval" says "We cannot show a frozen version of the first experiment's file." Fix: write "the first preregistration (a dated draft; Appendix A)" in all three places.

**N2. MAJOR. Statistics buries the rule (l.80-83).** Six terms appear undefined: family of five, corrected p, all-subtype metric, checkpoint plan, Yes rule, and "non-words plus splices", which the Word-breaks paragraph no longer defines. L.82 repeats §4's "No out of reach" without its arithmetic. Replace l.80-83 with:
> **Registration.** Before the main runs we fixed, in dated files of our repository (not a public registry), one decision contrast: the rise in word breaks per 100 words from k = 1 to k = 4, Spanish minus English, pooled over the three benchmarks. It reads Yes if its 95% interval lies above zero and No if its 90% interval lies inside ±1 break per 100 words, the *margin*. The plans made a human validation of the detector a precondition, and none exists, so the contrast is exploratory. Appendix A gives the earlier per-benchmark plan, the metric change after the pilot, the later plans and every deviation.

**N3. MAJOR. Determinism shown one-sidedly (l.74).** The paragraph omits what Limitations 5 and the Table 6 caption report, and leaves the replicate's reading to the reader. Fix:
> Rerunning the PARD MGSM cell on the second machine a week later reproduced all 400 outputs, so runs repeat on one machine; we have not compared tokens across machines. Two runs of one NLD-3B configuration, in different experiments, differ on 8 of 200 Spanish MGSM items (−2.0 points; Section 7).

**Minor**
- l.69, l.73: "the first experiment" and "the fine-tune" are never introduced. Name the three experiments in Models, checked against Appendix A.
- Benchmarks: "A *pair* is one problem, sentence or prompt in both languages; an *item* is one version; a *cell* is one model, decoder, benchmark and language."
- l.62: "so IFEval weighs most" does not follow. Rewrite: "...summed over its items, so longer outputs, mostly IFEval's, weigh more."
- Cost defines passes per word, which only the appendix uses, and omits passes per answer, which §7 uses. Swap them, and replace "prefill" with "the pass that encodes the prompt".
- l.39: "dose" is undefined. Rewrite: "the same k is a different share of the positions a step chooses from (4 of 8 for Fast-dLLM v2, 4 of 32 for NLD-3B)."
- l.9: "checks that the effect ... is not specific to one model" clashes with §4's "not replications". Rewrite: "shows on subsets whether the Spanish excess appears in another model family."
- l.48 says the pilot set the batch size; Appendix A says "a memory check" did. Give one account.
- l.41: the truncation rates repeat §4 l.63. Cut them here.
- "Zipf frequency" needs a gloss (log10 occurrences per billion words).
- No AI filler; the problem is density.

## Proposed opening

> We compare the same items in Spanish and English: 200 MGSM math problems, 962 FLORES+ sentences translated both ways and 491 IFEval instruction prompts. The main model, Fast-dLLM v2 7B, decodes them with the planners of Table 1 and is compared with Qwen2.5-7B-Instruct, the AR model it was converted from; NLD-3B and LLaDA-8B add checks on fewer items (Table 2). We measure task scores, word breaks per 100 words (an automatic, not yet validated count of malformed words) and forward passes, with paired 95% bootstrap intervals over items.

## Consistency with neighbours

- **Consistent:** Qwen 0.17 / 0.24 (abstract, §4, Limitations 1); 27/200 and 79.0 to 89.5 (Limitations 4); the margin of one break (intro, §4, conclusion); the machine split (§5, App. A, Limitations 6).
- **Inconsistent:**
  - "frozen" (N1).
  - One plan has four names: "fixed before the main runs", "frozen preregistration", "checkpoint plan" and "registration".
  - Run variation is quantified in Limitations 5 but not in §3 (N3).
  - Table 3's tokens-per-pass column mixes ratios of sums with the per-item means of NLD-3B and does not say so.

**Would move (not a finding):** the registration history to Appendix A; the truncation sentence to §4; passes per word to the appendix.
