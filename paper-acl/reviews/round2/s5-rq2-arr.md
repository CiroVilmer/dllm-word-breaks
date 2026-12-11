# Section 5 (RQ2): ARR review, round 2

Abbreviations: OPW = one-per-word, NAP = no-adjacent-pair, RP = random-paced.

**Summary.**
1. The core claim is now sound. The section leads with same-machine contrasts (−4.73 [−5.98, −3.55] against the placebo), discloses the machines and the registration, and words order as a hypothesis.
2. Round-1 items: 7 closed, 3 partly closed, 0 open.
3. New factual error: the promised rerun does not match the gap-run plan. That plan reruns k = 2 and PARD on a third VM, and does not rerun Threshold.
4. New reading errors:
   - NAP is called "blind to words", but it cuts same-word co-commits from 42.6% to 7.5%.
   - The abstract credits order with the remaining breaks, but out-of-order words hold 46.6% of them.
5. The section is honest but dense (107 numbers), and it repeats Section 4, Section 6 and Table 4.

## Closure of round-1 items

| Item | Status | Evidence |
|---|---|---|
| W1 machines | closed | "...so we lead with contrasts within one machine"; Limitation 6; App. A dev. 7 |
| W2 registration | closed | "The registration set these contrasts at k = 4; we ran them at k = 2"; dev. 5 |
| W3 pace control | partly | "keeps part of its word constraint". Still a refutation control (N5); intro and Background still say "pace control" (N4) |
| W4 NAP | closed as asked | My framing was wrong (N2) |
| W5 order | partly | "This is a hypothesis: the counts are descriptive". The abstract and intro overstate it (N3) |
| W6 square | partly | Confound in the second sentence; L2R − k=1, the interaction, VM column and paired block added. The rerun sentence is wrong (N1) |
| W7 Makarov | closed | "we do not call it a replication"; "same test set" |
| W8 accuracy | closed | "We detect no gain, although the MGSM interval allows a gain of +11.5" |
| W9 fragility | closed | "near the detector's false-alarm level" (N7) |
| W10 trade | closed | τ = 0.9 only, no wall clock, IFEval 1.47 vs 1.67 |

## New problems

**N1 (BLOCKER).** "a planned rerun on the second machine will test it." The plan in `specs/paper_gaps/preregistration.md` (§2) reruns plain Top-k at k = 2 and PARD on a new, third VM. It calls rerunning Threshold "a new decision". App. A Table 7 ("one cell on the other machine") is also wrong. Fix: "Replicates of plain Top-k at k = 2 and of PARD on a third machine will show whether machines change tokens; they do not rerun Threshold."

**N2 (MAJOR).** The sentence "NAP, which is blind to words, accounts for most of the drop ..., and word identity adds the rest" misreads NAP.
- A word's pieces are adjacent, so NAP also blocks most same-word co-commits.
- The co-committed share of Spanish multi-token words is 42.6% under plain Top-k, 7.5% under NAP and 0.3% under OPW.
- So NAP's −3.50 is mostly the treatment, not a locality effect. In round 1 I asked for the current wording; that was my error.

Fix: "NAP reads no boundaries but cuts the co-committed share to 7.5% (OPW: 0.3%). Across plain, placebo, RP, NAP and OPW, breaks fall with that share: 8.83, 8.65, 7.49, 5.33, 3.91 per 100 words at 42.6, 33.2, 30.8, 7.5, 0.3% (plain on the other machine)." This ordering is the section's best descriptive evidence. It also shows the placebo and RP are weak doses, not inert controls.

**N3 (MAJOR).** The abstract says the remaining breaks "fall on words whose pieces were not committed together, which we read as an effect of commit order". The intro sets the k = 1 share (60.8%) beside the OPW floor. Under OPW, out-of-order words hold 46.6% of the remaining breaks. The rest fall on in-order words, which break at 10.2 per 100 multi-token words against 4.0 at k = 1. Fixes:
- Abstract: "Fewer than half (46.6%) fall on words committed out of order; we read order as one further cause, a hypothesis."
- Intro: quote 46.6%.
- Section: say that in-order words hold the larger part of the floor.
- Section: add that the L2R criterion does not isolate within-word order, because L2R also fixes order across words and ran on the other machine.

**N4 (MAJOR, consistency).** The intro ("against a pace control") and Background ("a pace control") contradict the section: RP leaves 30.8% of words co-committed. Fix: "a control that matches its token count".

**N5 (MINOR).** The refutation criterion uses RP, but the registered pair was NAP and the placebo (dev. 5). Both of those contrasts exclude zero. Add: "The registered pair was NAP and the placebo; we add RP."

**N6 (MINOR).** "the placebo sits close to the reference, which suggests a small machine offset". The placebo is not inert (33.2% co-committed), and its interval [−1.53, +1.18] allows an offset as large as RP's −1.34. Write: "if the placebo has no effect, its interval bounds the offset at about 1.5."

**N7 (MINOR).** "We detect no Spanish excess per checked word": both intervals lie below one, as Section 4 says. Say so, and attribute it to the detector using the anchor's rates (es 0.17, en 0.24).

**N8 (MINOR).** Scope:
- "parallelism costs accuracy under confidence order and little at the frontier" holds only in Spanish; the English interaction ends at +0.0.
- "the Spanish excess comes with confidence order" crosses machines.
- "(other machines, unpaired intervals)" is wrong for L2R.
- At k = 4, add the registered OPW minus plain (−7.17 [−8.65, −5.75], across machines). Add too that RP and OPW gain +5.0 and +4.5 MGSM points at 7.86 and 3.44 breaks.

**N9 (MINOR).** "Both papers show ... the frontier keeps most of the parallelism". The reading log supports this for Makarov (2.78 vs 2.85 tokens per forward). For Hou and Kwok it records only a speedup over AR. Also give the like-for-like step at window 8: +1.9 for Makarov, +10.5 [+5.0, +16.0] for us.

**Neighbours (MINOR).**
- The abstract calls PARD's 0.42 "near the 0.17", but the section puts it +0.25 [+0.18, +0.33] above. Use L2R for "near"; Section 6 says "close" too.
- Limitation 7 labels [−2.5, +5.0] "PARD against L2R". That interval is L2R − PARD.
- The abstract says "never commits two pieces of one word"; write "predicted word".
- All other shared values match.

## Scores

| Criterion | R1 | R2 | Reason |
|---|---|---|---|
| Soundness | 3.0 | 3.5 | Same-machine core holds; N2, N3 open |
| Contribution | 3.5 | 3.5 | Unchanged; Makarov framed fairly |
| Experimental design | 3.0 | 3.0 | Same design, now described accurately |
| Limitations | 2.5 | 4.0 | Machines, registration, hypotheses disclosed; N1 |

## Move or cut

- Square: the step estimates (in Table 4).
- Per-checked ratio: keep it in Section 4 only.
- FLORES+ PARD − L2R: already in Section 6.
- k = 4 and IFEval tokens per pass: to an appendix table of the arms.
