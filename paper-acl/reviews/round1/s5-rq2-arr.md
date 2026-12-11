# Section 5 (RQ2: Why? Word Boundaries and Order): ARR review, round 1

**Summary.**
1. The core result holds and is better supported than the text shows: the same-machine contrasts one-per-word minus placebo (-4.73 [-5.98, -3.55]) and minus random-paced (-3.58 [-4.56, -2.60]) are already in `checkpoint-2/plots/data/contrasts.csv`, but the section leads with arm-minus-reference contrasts whose reference ran on another VM, and it never says so.
2. The grouping-rule contrasts were registered (Q3b.1, Q3b.2, at k = 4, including one-per-word minus no-adjacent-pair and minus placebo). The paper calls them unregistered, runs them at k = 2, and leaves out the k = 4 one-per-word and random-paced cells, which exist.
3. The "pace control" is not word-blind. It slows down only on steps where one-per-word would, and those are steps whose top-2 candidates sit inside one predicted word. "Tests whether a slower pace alone helps" is wrong as written.
4. Order as a second mechanism is an inference, not a finding. The k = 1 vs L2R contrast crosses machines, and the within-word mechanism ("end before beginning") is never measured, although the per-word reveal steps to measure it are on disk. A quick pass over them supports it only in part.
5. The order x parallelism square confounds order with machine. The English confidence cells sit well below two external references, "replicates Makarov et al." overstates a sign agreement, and "nothing in the decoder is left to trade" is a slogan that the section's own numbers contradict.

## Scores (this section only)

| Criterion | Score (1-5) | One-line reason |
|---|---|---|
| Soundness | 3.0 | The intervention result is sound once anchored on same-machine contrasts. Several readings (pace, order, square, "no more fragile", "nothing left to trade") go beyond the evidence. |
| Contribution vs related work | 3.5 | The first intervention with a placebo on word-internal breaks (Xu and Cai, Lee et al. only observe). It adds a Spanish half and a word-form outcome to Makarov et al.'s square. The overlap of no-adjacent-pair with DUS spacing is not drawn. |
| Experimental design | 3.0 | Good arms (placebo, adjacency, pace) on paired items. Weak points: a pace control that leaks word information, a reference on another machine, k = 2 instead of the registered k = 4, no FLORES+ arms, n = 200 for accuracy. |
| Handling of limitations | 2.5 | The machine caveat is given only for the square, and last. The arms' machine split is undisclosed in the section, the Limitations and the deviations. The registration status is misreported. One honest hypothesis sentence is undone by the headings, the introduction and the conclusion. |

## What the section claims

- Forbidding two pieces of one predicted word in one step (one-per-word, k = 2) lowers Spanish word breaks from 8.83 to 3.91 per 100 words. A placebo boundary and a pace control do much less, so "the boundary matters; the pace explains little."
- That repair leaves task accuracy unchanged ("two consequences of the planner").
- The remaining floor comes from out-of-order commits. Frontier decoding removes it, so "two mechanisms break words."
- At the frontier a Spanish multi-token word is no more fragile than an English one.
- In the order x parallelism square, the frontier raises accuracy in both languages, and parallelism costs accuracy only under confidence order. The English half "replicates" Makarov et al.
- PARD keeps parallelism at L2R accuracy, "so nothing in the decoder is left to trade."

## Strengths

- A real intervention on paired items with a placebo and an adjacency control. This is the design that Xu and Cai (2026, Sec. 5) call for ("disentangle ... tokenization ... and decoding order") and that no cited paper runs (group1 and group2 reading logs: Xu and Cai, Lee et al., CoDiLA and LSP observe or assert word damage; none intervenes on the word boundary with a control).
- The manipulation succeeded on the final text, which the section does not say. Under one-per-word only 115 of 40,806 Spanish multi-token words (0.3%) had two pieces committed in the same pass, against 20,311 of 47,700 (42.6%) under plain top-k (`checkpoint-2/plots/data/mechanism.csv`). The rule was delivered almost perfectly even though R3 agrees with the final words on only 86.7% of Spanish tokens.
- One-per-word does not move errors from non-words into repetition: duplicates per 100 words stay at 1.61 vs 1.48 (MGSM es) and 7.01 vs 7.12 (IFEval es) (`checkpoint-2/tables/table38.md`). So the drop in breaks is not a relabelling.
- The accuracy part of the square is handled with restraint ("their difference ... does not exclude zero ... we cannot say that Spanish loses more to parallelism").

## Weaknesses, most damaging first

### W1. The arms are compared with a reference from another machine, the section does not say so, and the same-machine contrasts are not reported

The plain top-k k = 2 reference (8.83) is checkpoint 1's cell on Ciro's VM. All four arms ran on Franco's VM, with token identity between the VMs never measured (registry notes on every `arm.*` key; `checkpoint-2/RESULT.md` items 3 and 13; `paper_gaps/preregistration.md` section 2). Section 5 is silent about this. Limitations item 4 mentions only the cells of Table 4. Appendix deviation 5 ("The cells ordered by confidence and the frontier cells ran on two virtual machines") is wrong for the arms: they are confidence-ordered and ran on the frontier cells' VM, while their reference did not. The paper also notes that outputs change with batch composition (4 of 48 Spanish outputs identical between batch 1 and 16), so a cross-machine term cannot be dismissed by assumption.

The registered-style contrasts between arms are all same-machine, and they answer the section's own refutation criterion ("fails if the placebo or the pace control lowers breaks as much as one-per-word") directly:

| Spanish, MGSM + IFEval, k = 2 | Estimate [95% CI] | Source |
|---|---|---|
| one-per-word - placebo | -4.73 [-5.98, -3.55] | `checkpoint-2/plots/data/contrasts.csv` |
| one-per-word - random-paced | -3.58 [-4.56, -2.60] | same file |
| one-per-word - no-adjacent-pair | -1.42 [-2.34, -0.53] | reviewer computation from `results/cp2-arms-*/items.csv` (same exclusion, stratified paired bootstrap, 10,000 resamples, seed 0; reproduces the two published rows to 0.03) |

**Required change.** Lead the paragraph with these three contrasts. Keep the arm-minus-reference numbers as context and say in that sentence that the reference ran on another machine. Fix Limitations item 4 and Appendix deviation 5 to cover the arms. Add one sentence: "the placebo and every English arm contrast lie within 0.2 breaks per 100 words of the reference, which bounds a machine offset on this rate if the placebo has no effect; H2 measures identity directly."

### W2. Registration is misreported, and registered cells that exist are not reported

The main preregistration (`specs/comparison_experiment/spec-final/preregistration.md`, Q3b.1 l. 153-164 and Q3b.2 l. 166-174) registered, for Fast-dLLM v2 on MGSM and IFEval (and LLaDA on MGSM and FLORES+), at **k = 4**:
- one-per-word minus co-reveal, δ = 1, with a score guard;
- one-per-word minus no-adjacent-pair and one-per-word minus placebo, with Holm m = 8 and the label "word identity matters beyond adjacency" when both are negative.

The arms were later run at k = 2 (decision of 2026-11-12, `worker/prompt-final.md` l. 223). One-per-word and random-paced were also run at k = 4 and 8 in checkpoint 3. Appendix A says "We did not register ... the grouping-rule contrasts", yet its deviation 4 calls the placebo "registered". These two statements cannot both stand.

**Required change.**
- In Appendix A, list Q3b.1 and Q3b.2 as registered. Add two deviations: k changed from 4 to 2, and no-adjacent-pair and placebo were run at k = 2 only. Keep the exploratory label, which is still correct because the validation gate failed (deviation 2), but give the right reason.
- Report the two registered contrasts that exist: one-per-word minus no-adjacent-pair and one-per-word minus placebo (W1).
- Add the k = 4 cells as a dose check. At k = 4 the same-machine contrast one-per-word minus random-paced is -4.42 [-5.71, -3.18] in Spanish and -0.39 [-0.68, -0.13] in English (reviewer computation, same method). The unpaired union rates are one-per-word 3.52, random-paced 7.98 and plain top-k 10.51 (`checkpoint-3/RESULT.md`, no IFEval exclusion).

### W3. The pace control is not a pure pace control

`RandomPaced.select` (`src/dllm_planners/decoding/planners/grouping.py`) sets c_t to the number of positions one-per-word would commit and draws c_t of the plain top-k positions. One-per-word commits fewer than k only when every remaining candidate shares the top candidate's predicted word, because it fills up to k from other words and word-less candidates never block. At k = 2 the control therefore drops a position only on steps where the top-2 pair lies inside one predicted word, and on those steps it removes the same-word co-commit just as one-per-word does. It is "one-per-word restricted to shortfall steps, with a random survivor", not "a slower pace alone". Its -1.34 cannot be read as the pace effect. It also carries the cross-machine term (W1).

The stronger pace evidence is already in `table38.md`. One-per-word barely changes the realized pace (tokens per pass, MGSM es 1.859 to 1.819, IFEval es 1.874 to 1.800; shortfall on 2.4% and 5.1% of steps) while it halves the breaks.

**Required change.** Describe the control as "matches one-per-word's count at every step by dropping a random member of the plain top-k pair. It slows down on the same steps as one-per-word but does not choose a replacement from another word." Report the realized tokens per pass of each arm next to Figure 3. Drop "so it tests whether a slower pace alone helps". If a pure pace control is wanted, it needs a word-blind drop schedule, for example dropping one position at random steps at one-per-word's shortfall rate.

### W4. No-adjacent-pair is not interpreted, and the heading overstates the word boundary

A rule with no word information (no-adjacent-pair) removes -3.50 of one-per-word's -4.92, or 71%. Word identity adds -1.42 [-2.34, -0.53] beyond adjacency (W1 table). That is the registered Q3b.2 question, and the answer is "yes, but modestly". "The boundary matters" hides that locality does most of the work. No-adjacent-pair is also close to the spacing principle of DUS (Luxembourg et al. 2026, Sec. 3.3, group2 log: "avoid selecting strongly coupled (typically nearby) indices"), which Background cites but this section does not connect.

**Required change.** Retitle the paragraph, for example "Committing neighbours together causes most breaks; the word boundary adds to it". Add: "A rule that only forbids adjacent positions, close to the spacing of DUS, removes 3.50 of the 4.92. Forbidding pieces of the same predicted word removes 1.42 more [-2.34, -0.53], same machine." Change the Figure 3 caption from "respecting the word boundary removes Spanish breaks" to "halves Spanish breaks".

### W5. "Order" is an inference presented as a finding, and the floor argument skips a step

The heading states "it is a matter of order". The introduction ("The breaks that remain come from committing pieces out of order") and the conclusion ("A planner breaks a word when it commits two of its pieces together or commits them out of order") state it as fact. Only one sentence in the section calls it a hypothesis. The evidence:

1. "Committing pieces together cannot explain them [the 3.91 floor]" is argued from the rule's definition. That argument is invalid on its own, because the rule acts on predicted words. The measured support exists and is not cited: only 87 of the 7,072 one-per-word Spanish breaks are in words whose pieces were co-committed (`mechanism.csv`).
2. The floor (3.91) is about 1.5 above the k = 1 rate (2.41). That excess is neither same-word co-commit nor present at one token per step. The section does not account for it.
3. "Decoding at the frontier removes ... the floor": the k = 1 vs L2R contrast is the clean order contrast (both one token per pass). It crosses machines and has no interval for the difference. Its L2R side is given per benchmark (0.06, 0.34, 0.22), while k = 1 is pooled over MGSM and IFEval.
4. The mechanism named ("commit the end of a word before its beginning") is never measured. The per-word rows store `reveal_fwds` for every piece (`results/*/metrics/broken_words@2/*.jsonl`; Table 41 of checkpoint 2 shows 4 of 6 sampled Spanish breaks with the suffix committed first). A quick reviewer pass over those rows (no IFEval exclusion, Zipf 1.5, no interval, observational) gives:

| Cell (Spanish, MGSM + IFEval) | Multi-token words | Pieces committed left to right: breaks per 100 | Some piece committed before a piece on its left: breaks per 100 | Share of breaks in out-of-order words |
|---|---|---|---|---|
| top-k k = 1 | 39,575 | 8.5 | 38.5 (18% of words) | 50% |
| one-per-word k = 2 | 43,246 | 16.4 | 45.8 (22% of words) | 43% |

Out-of-order words break about 4.5 times as often, which supports the hypothesis. Half of the k = 1 breaks, however, are in words whose own pieces were committed in order, at a rate (8.5 per 100 multi-token words) an order of magnitude above L2R's 0.71 (scopes differ slightly: L2R's figure pools three benchmarks with the exclusion). So "order" works across words too, for example when the right context is committed first. The within-word story explains about half of the floor.

**Required change.** Retitle the paragraph ("A floor remains, consistent with order") and keep the hypothesis wording in the introduction and conclusion. Cite the co-commit count for point 1, state the excess over k = 1 for point 2, and give a paired interval for k = 1 minus L2R on MGSM + IFEval for point 3. Either add the reveal-order analysis, controlling for confidence because out-of-order words may simply be the harder ones (`min_conf` is in the rows), or drop the mechanistic sentence "when the model has not yet fixed which word it is writing". The interventional test would be a word-gated planner (confidence order across words, left to right within a word), which the repository's own planner taxonomy lists as planned.

### W6. The square: order is confounded with machine, the confidence cells are anomalous, and the key interaction is missing

- Both confidence cells ran on one VM and both frontier cells on the other, so the order main effect (+7.25, +8.50) and PARD minus threshold (+11.5, +10.5) are fully confounded with machine. The caveat comes last, after "replicates".
- The English confidence-order MGSM scores (76.5, 73.0) sit far below the PARD paper's confidence-order GSM8K scores for the same model (83.6, 82.5), while the frontier cell matches (PARD 83.5 vs 83.8). The authors' checkpoint-4 preregistration records this as "not explained" (`specs/comparison_experiment/checkpoint-4/preregistration.md` l. 301). Whatever depresses those two cells inflates the order effect. The paper should say so.
- The paper reports only the adaptive order contrast. At one token per step the Spanish order effect is +3.0 [-4.0, +10.0] (L2R minus k = 1; English +6.5 [+1.5, +11.5]; reviewer computation). "Raises MGSM accuracy in both languages" does not hold for the one-token pair in Spanish.
- The claim "parallelism costs accuracy under confidence order ... and close to nothing at the frontier" is an interaction claim given as two simple effects. The interaction (threshold minus k = 1) minus (PARD minus L2R) is -8.5 [-16.0, -1.0] in Spanish and -4.0 [-8.0, +0.0] in English (reviewer computation, paired over 200 items). It is a difference of within-machine differences, so a machine main effect cancels. It is the most robust number in the square and should be reported.
- "On word form we can [say Spanish loses more to parallelism]" is contradicted by the square itself. In Table 4, adaptive parallelism adds +0.17 (threshold vs k = 1) and +0.21 (PARD vs L2R) Spanish breaks per 100 words. The Spanish excess under the adaptive rule (2.53 vs 0.15) is already there at k = 1 (2.36 vs 0.14). In the square, the Spanish word-form gap is an order effect. The parallelism claim holds only for the fixed k of Section 4.
- Table 4 has no intervals and no machine column.

**Required change.**
- Move the machine caveat into the first sentence about order. Mention the anomaly against the PARD paper.
- Report L2R minus k = 1 and the interaction with intervals.
- Replace "on word form we can" with "Under a fixed k Spanish loses more word form to parallelism (Section 4). Under the adaptive rules of this square, parallelism adds little and the Spanish excess comes with confidence order."
- Add a machine column and intervals (or a pointer to them) to Table 4.
- State that H2 as planned reruns only the k = 2 co-reveal cell. The square's confidence cells stay cross-machine unless that replicate is token-identical.

### W7. "Replicates Makarov et al." overstates a sign agreement

The reading log confirms order +5.3 and parallelism -1.9 for Fast-dLLM v2 on GSM8K at a 128-token window (Table 2; Table 9 gives -1.9 +/- 0.9). Against that:
- Our English parallelism effect is -1.50 [-3.50, +0.26], so its sign is not established.
- Our order effect (+8.5) is larger than theirs although our window is 8 tokens. Their Limitations say the effects are large mainly beyond the training block, so a narrower window should give a smaller order effect, not a larger one.
- "On another benchmark" is inaccurate. MGSM's English items are the first 250 GSM8K test problems (Shi et al. 2022, Sec. 2, group3 log), so ours is a 200-problem subset of the same test set with a different prompt.

**Required change.** "The English half agrees in sign with Makarov et al. (2026), who cross the same two choices for this model on the full GSM8K test set with a 128-token window. Our order effect is larger and our parallelism effect is not distinguishable from zero."

### W8. "Repairing word form does not repair the task" reads a wide null as a result

One-per-word removes about half of the breaks, not all, so "removing the first" is inaccurate. The MGSM interval [-2.5, +11.5] allows a gain larger than most effects in the paper. Better evidence exists:
- IFEval, where strict accuracy depends on word form more directly than a final number does, gives -0.4 [-4.5, +3.5].
- No-adjacent-pair removes 3.50 breaks with a 0.0 MGSM change.
- At k = 4, random-paced matches one-per-word's Spanish MGSM score (0.170 vs 0.165) with more than twice its breaks (`checkpoint-3/RESULT.md`).

**Required change.** Rewrite as: "Halving Spanish word breaks changes accuracy by +4.5 points on MGSM [-2.5, +11.5] and -0.4 on IFEval [-4.5, +3.5]. We detect no gain, and across rules the drop in breaks does not track accuracy. We read word form and task accuracy as separate outcomes of the planner, a reading that 200 MGSM items cannot settle." Drop "We report this as a result".

### W9. "At the frontier a Spanish word is no more fragile than an English one" claims equivalence from a CI that contains one

The intervals [0.3, 1.1] and [0.5, 1.3] contain one, which is absence of evidence. At the frontier both rates are at the level of the AR source model (Table 4: L2R 0.21 and 0.06 against Qwen 0.17 and 0.24), where the detector's false alarms dominate. A per-multi-token ratio there measures the detector's floor as much as fragility. "Only because it has more multi-token words" is a causal decomposition that nothing in the section tests. The registry also marks the per-multi-token rate as an upper bound, and this section drops that caveat.

**Required change.** Retitle ("At the frontier the per-word excess is no longer detectable"). Report the ratio and say that the rates are at the AR model's level. Drop "only because". Restore the upper-bound note.

### W10. "PARD keeps the parallelism ... nothing in the decoder is left to trade" is a slogan

- Under PARD Spanish still commits 1.76 tokens per pass against 2.25 in English, so Spanish pays about 28% more passes per token. That is the language gap in forward passes that Section 4 and the conclusion tell readers to report.
- "The faster one" refers to tokens per pass. Wall clock was not measured for PARD, and the paper's own pilot shows the threshold decoder slower than AR in Spanish at batch 16 (0.69).
- Only τ = 0.9 was run, so no accuracy-speed curve exists from which to conclude that there is nothing to trade.
- On IFEval PARD commits fewer tokens per pass than threshold (1.46 vs 1.62, es and en pooled; `checkpoint-3/RESULT.md`), so "keeps the parallelism" holds on MGSM only.
- "Removes the word-form gap" (also in Section 6's first sentence and the Table 4 caption): PARD's Spanish rate (0.42) is 2.5 times Qwen's (0.17), and its gap (+0.33) has no interval.

**Required change.** "PARD commits 1.76 tokens per forward pass in Spanish and 2.25 in English on MGSM, close to threshold's 1.71 and 2.44, at the accuracy of L2R. Among the planners we ran, frontier decoding with a threshold gives the lowest Spanish break rate at the parallelism of the default decoder. Spanish still gets about a fifth fewer tokens per pass than English." Drop the last clause, change "removes" to "reduces to near the AR model's level", and qualify the caption ("on MGSM").

## Answers to the lead's specific questions

**1. Does the design support a causal reading?** Yes for the narrow claim that "forbidding same-word co-commits lowers Spanish word breaks for Fast-dLLM v2 at k = 2 on MGSM and IFEval", provided the claim rests on the same-machine contrasts (W1) and the manipulation check (0.3% vs 42.6% co-committed multi-token words).
- **R3.** The 86.7% token agreement is a weaker objection than it looks. R3 errors change *which steps* the rule slows, not *whether* the final words end up co-committed, and the manipulation check shows they almost never were. That agreement was measured on pilot k = 1, k = 4 and τ = 0.9 cells, not on the arms. Say so.
- **Pace control.** Not valid as a pace control (W3).
- **Placebo.** Reasonable as "any boundary-like constraint", which is how Q3b.2 framed it. It is not inert on the treated quantity, though: it cut the co-committed share of Spanish multi-token words from 42.6% to 33.2% (`mechanism.csv`) without lowering breaks. That is worth one sentence.
- **Reference machine.** As written, every number in the paragraph "The boundary matters" carries an unmeasured machine term.

**2. Is the second mechanism (order) an inference or a finding?** It is an inference (W5).
- "Confidence order breaks more Spanish words than frontier order at one token per pass" is a large cross-machine contrast (2.41 vs about 0.2) and can be stated as measured, with the machine caveat.
- "Out-of-order commits within a word" as the cause is a hypothesis. The released reveal steps support it in part (about half of the k = 1 breaks) and can be analysed without a GPU.
- "Two mechanisms" also leaves about 1.5 breaks per 100 words of the one-per-word floor unexplained.

**3. Does the square support its conclusions with two machines and n = 200?** Partly (W6).
- **Supported.** The within-order parallelism effects (same machine). The Spanish interaction, once reported, at -8.5 [-16.0, -1.0]. The refusal to claim a Spanish-English difference in parallelism cost.
- **Not supported as stated.** "Raises accuracy in both languages", because the order effect crosses machines, comes from anomalous confidence cells, and is +3.0 [-4.0, +10.0] in Spanish at one token per step. "On word form we can", which the square contradicts.
- **Resolution.** At n = 200 intervals are about +/- 7 points, so effects of the 2-point relevance threshold registered for checkpoint 4 cannot be resolved.

**4. Is "the English half replicates Makarov et al." fair?** No. The signs agree. The parallelism sign is not established in our data, the order magnitude is larger in a narrower window (the opposite of their limitation), and the benchmark is a subset of theirs, not "another" (W7).

**5. Is "nothing in the decoder is left to trade" justified?** No (W10). Spanish keeps a forward-pass gap under PARD, wall clock is unmeasured, only one τ was run, and the claim does not hold on IFEval.

## Questions for the author response

1. Why does Section 5 report arm-minus-reference contrasts across machines instead of the same-machine arm-vs-arm contrasts in `contrasts.csv`? Will you add one-per-word minus no-adjacent-pair?
2. Q3b.1 and Q3b.2 registered these contrasts at k = 4. Why k = 2, and why are the existing k = 4 one-per-word and random-paced cells left out?
3. Do you agree that random-paced drops a position only on steps where the top-2 candidates share a predicted word? If so, what does its -1.34 estimate?
4. Can you report break rates by within-word reveal order for k = 1 and the arms, controlling for confidence, before calling order a mechanism?
5. What explains English confidence-order MGSM scores of 76.5 and 73.0 against 83.6 and 82.5 in the PARD paper and 82.0 and 79.4 in Makarov et al., when your frontier cells match theirs? Will H2 rerun k = 1 and threshold, or only the k = 2 cell?
6. Why were FLORES+ arms not run, given that translation has the highest Spanish break rates?
7. What exactly does "nothing in the decoder is left to trade" claim, given 1.76 vs 2.25 tokens per pass?

## Minor and wording

- "lowers that by -4.92": a double negative. Write "lowers it by 4.92 [3.92, 5.97]" or "changes it by -4.92".
- Figure 3: annotate the reference rate (8.83) and mark k = 1 minus k = 2 (about -6.4 on the same items) as a dashed line, so readers see what share each rule removes. Add realized tokens per pass per arm. The caption phrase "no rule changes it by more than its interval" means "no interval excludes zero"; say that. Filled vs hollow markers read well in grayscale.
- Table 4: the score difference is en - es and the word-break difference is es - en. Use one direction, or label both "Spanish deficit".
- The C2 intervals (k = 1 2.41 [2.05, 2.83], the per-multi-token ratios) use 4,000 resamples per the registry, while Setup says every interval uses 10,000.
- "In English no rule moves the rate by more than 0.16": these are point estimates on a base of about 0.42, and the English intervals reach +/- 0.46. Add "(all intervals contain zero)". Per multi-token word, English also responds (one-per-word 13.8 vs 19.4 per 100, `mechanism.csv`), which supports exposure as the reason the English effect is small.
- State in the first paragraph why only k = 2 and why only MGSM and IFEval.
- "The hypothesis fails if ..." reads as a registered criterion. Add "(set after the registration; Appendix A)".

## Reviewer computations (CPU only, unreviewed)

Scripts (temporary scratchpad, may be cleared): `C:\Users\cirov\AppData\Local\Temp\claude\s\256818131664\scratchpad\order_check.py`, `C:\Users\cirov\AppData\Local\Temp\claude\s\256818131664\scratchpad\opw_nap.py`, `C:\Users\cirov\AppData\Local\Temp\claude\s\256818131664\scratchpad\opw_rp_k4.py`, `C:\Users\cirov\AppData\Local\Temp\claude\s\256818131664\scratchpad\square_interaction.py`. They read the main checkout's `results/cp2-arms-*`, `cp3-dllm-*`, `cp4-dllm-mgsm`, `cp1-main-mgsm` `items.csv`, and the per-word rows under `metrics/broken_words@2/` (k = 1 rows from `dllm-planners-analysis/results/cp1-main-*`).
- Arm contrasts: ratio of sums, non_word + splice, Zipf 1.5, 28 IFEval pairs excluded, paired bootstrap stratified by benchmark, 10,000 resamples, seed 0. This reproduces the published one-per-word minus random-paced (-3.58 [-4.56, -2.60]) and minus placebo (-4.73 [-5.98, -3.55]) to within 0.03 on the bounds.
- Square: `quality_primary` (standard extractor), paired over the 200 items, 10,000 resamples, seed 0. The point values match Table 4.
- Reveal order: multi-token, non-skipped words. "In order" means strictly increasing reveal steps left to right. No IFEval exclusion and no interval. Observational.
