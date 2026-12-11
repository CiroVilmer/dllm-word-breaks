# Section 5 (RQ2): Newcomer re-review, round 2

**Summary.**
1. Easier to follow: rules say what they skip, same-machine contrasts lead, Table 4 is a square.
2. The point is buried: twelve design sentences before a result; twelve estimates in the square paragraph.
3. Two sentences are wrong: the registered contrasts, and Spanish tokens per pass under PARD.
4. Two readings outrun the numbers: the same-machine accuracy contrast is missing; most breaks left under one-per-word are in-order words, which the abstract credits to order.
5. Round-1 items: 7 closed, 4 partly, 1 not closed.

## Closure of round-1 items

| Round-1 item | Status | Evidence |
|---|---|---|
| "does not repair the task" contradicts Table 4 | closed | "Fewer breaks, no detected change in accuracy" |
| Vague refutation, no paired contrasts, registration unstated | partly | l.14, l.26; registration wrong (N1) |
| What each control rules out | partly | nap, random-paced explained; placebo's 33.2% unread (N7) |
| How rules know unwritten words | closed | l.7 |
| Floor: 3.91 vs 2.41, order inferred, refutation | partly | l.40–46; in-order remainder unaccounted (N4) |
| Machine cross-reference | closed | Section 3 names both VMs; VM column |
| "in Spanish alone" | closed | "−2.13 … against −0.07 in English" |
| "no more fragile", "only because" | closed | gone (see N6) |
| Table 4 not a square, no intervals | closed | Per step, VM, paired steps; add "MGSM and IFEval" after 2.41 (Table 4: 2.36) |
| Square paragraph too dense | not closed | 12 estimates, 10 intervals (l.97–103) |
| "at the accuracy of L2R", "nothing left to trade" | closed | l.114, l.117–118 |
| Fig. 3 caption: baselines, reading | partly | baselines added; no reading for (a) |

## New problems

**N1 (BLOCKER).** l.15, "The registration set these contrasts at k = 4", follows the placebo and random-paced contrasts. Appendix A and spec Q3b.1–2 registered one-per-word against plain Top-k, no-adjacent-pair and the placebo, never random-paced. Fix: "The registration set three contrasts at k = 4, against plain Top-k, no-adjacent-pair and the placebo; we ran them at k = 2 after the main runs and added random-paced, so all analyses here are exploratory."

**N2 (BLOCKER).** l.117: "Spanish still gets fewer tokens per pass than English under PARD, so the language gap in forward passes (Section 4) stays". l.115 gives IFEval 1.47 against 1.46, and Section 4 discusses no such gap. Fix: "On MGSM Spanish gets fewer tokens per pass than English under PARD (1.76 against 2.25), as under Threshold (1.71 against 2.44); on IFEval they are equal."

**N3 (MAJOR).** l.35 uses the cross-machine +4.5 [−2.5, +11.5] although l.16 says "we lead with contrasts within one machine". The same-machine contrast, one-per-word minus placebo, is +7.0 [−1.0, +14.5] (Figure 3b, `armsb.opw.score.mgsm.es`), absent from the text. Fix: lead with it, then "Both intervals contain zero and allow gains above ten points; 200 items cannot tell whether fewer breaks bring more correct answers."

**N4 (MAJOR).** Under one-per-word, out-of-order words hold 46.6% of breaks (3,298 of 7,072), so 53.4% fall on words committed neither together nor out of order. The abstract ("The breaks that remain … which we read as an effect of commit order") and conclusion credit them to order. Also, L2R reorders the whole text, so "L2R breaks fewer" (l.46) does not isolate order within words. Fix l.45: "Under one-per-word most remaining breaks (53.4%) fall on in-order words, which neither mechanism explains." Abstract: "at one token per step, words committed out of order hold 60.8% of the breaks, which we read as a second mechanism (a hypothesis)."

**N5 (MINOR).** Square paragraph: open with "Under confidence order, several tokens per step cost Spanish 8.5 more MGSM points than at the frontier [−16.0, −1.0] (English −4.0 [−8.0, +0.0]); this contrast cancels any offset a machine adds to both its cells. The order effects (+7.25, +8.50) cross machines." Leave the steps to Table 4.

**N6 (MINOR).** Heading l.48 and abstract call PARD "near" the AR level, but PARD minus Qwen is +0.25 [+0.18, +0.33]. Heading: "The frontier brings Spanish breaks to the AR level (L2R) or close to it (PARD)". l.52–53 gives ratios below one, then says they "say little": move to the appendix, or note that the AR model breaks 0.48 Spanish and 3.91 English per 100 multi-token words, so there the ratio measures the detector.

**N7 (MINOR), missing readings.** l.31: "the placebo still blocks a fifth of same-word pairs, so the contrast with it is conservative". l.11: "there it splits a same-word pair, so the contrast with it understates the word effect". l.41: "(k = 1 ran on the first machine; intervals not paired)".

**N8 (MINOR).** Figure 3: lower rows name the comparator, so their sign means the opposite of the upper rows; label "one-per-word − placebo". Add the reading of (a); say why (b) shows the placebo only. Table 4: "confidence − frontier" reads as a cell difference; explain "--"; define "anchor"; state that the accuracy gap stays (+15.0, +18.5, +20.0); use Table 1's labels ("Fixed/Adaptive" there, "one/several" here).

**N9 (MINOR).** "Relation to earlier work" repeats Background l.55–58, which says "We repeat their square" where this says "not a replication". l.110: H2 reruns plain k = 2, not the square cells.

## Consistency with neighbours

Values agree (−4.73, +4.5, 98.8%, 0.42/0.21/0.17, +0.33, +7.25/+8.50). Wording differs: N4, N6 (abstract, conclusion); "pace control" (Introduction, Background) against "same token count" here; the abstract's "never commits two pieces of one word" against "predicted word" and 0.3% co-committed.

## Proposed opening

> At two tokens per step, forbidding two pieces of one predicted word in a step lowers Spanish word breaks by 4.73 per 100 words against a placebo boundary [−5.98, −3.55]; a rule that only keeps neighbours apart gets most of the drop against plain Top-k, and we detect no change in accuracy. The remaining breaks are not same-step commits, and committing from the leftmost masked position cuts Spanish breaks from 2.53 (Threshold) to 0.21 (L2R) and 0.42 (PARD), against 0.17 for the AR model, while the MGSM gap stays (+18.5, +20.0; +15.0 at k = 1). Everything here is exploratory, and contrasts with plain Top-k or between confidence and frontier cells cross two machines.

**Would move:** "Relation to earlier work"; the per-checked ratio; the k = 4 sentence; the word-break half of the square paragraph. **For the lead:** 53.4% needs a derived key (`order.opw.es.breaks` − `.breaks.out`).
