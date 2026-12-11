# Section 8 (Conclusion) and Limitations: ARR reviewer, round 2

**Summary.**
1. Most round-1 items are closed; the Limitations are now candid and quantitative.
2. New BLOCKER: Limitation 1 says a higher frequency threshold "bound[s] false alarms"; it cannot.
3. Four MAJOR: out-of-order reading vs Section 5's 46.6%; relative-rise caveat missing; Threshold result at one tau; practice 3 not matched in parallelism.
4. The widening range differs between abstract (+10.0 to +15.0) and conclusion/L4 (+10.0 to +16.5).
5. ARR rule respected in spirit; three numbers appear in no main section.

## Closure of round-1 items

| Item | Status | Evidence |
|---|---|---|
| W1 "registered test" | Closed | "a contrast fixed before the main runs and exploratory until the detector is validated" |
| W2 unfavourable registered results | Closed | Sec. 6 reports FLORES+ Q2 and IFEval; L11 "its checks do not rule out a quality loss"; L12 "+0.47" |
| W3 Threshold contrast | Closed | "the rise is +0.16 [-0.20, +0.49], inside our margin"; L2 (see N4) |
| W4 "joint training" | Closed | "with the weights fixed ... -0.5 [-6.0, +5.5]"; L10 "tests the decoding mode, not joint training" |
| W5 mechanism as law | Partly | "a hypothesis"; 98.8% answers boundary leakage; L8 gives 86.7%; see N2 |
| W6 run variation | Closed | L5; Table 6 caption |
| W7 saving, fine-tune | Closed | "nine of the ten ... Swahili ... is the exception"; fine-tune dropped (see N6) |
| W9 "local", "five times" | Closed | Both gone |
| 5b widening scope | Partly | "across extractors and planners": MGSM only by implication; IFEval +5.09 [-1.02, +11.00] absent |
| Practices | Closed | "faster" gone, Fayyaz credited, "we detect no change" (see N5) |
| L-item 2 extractors | Partly | L4 omits that NLD-3B and all of Sec. 7 use the final-answer extractor alone (163/200 disagreements on NLD AR English, Table 5) |
| L-item 4 machines | Partly | L6 omits the word-break order effect (-2.13) and PARD against Threshold |
| L-item 10 | Closed | L3 |
| Missing: wall clock, late registration, boundaries | Closed | L9, L12, L8 |
| Missing: one tau, one window | Not closed | Cut for length |
| E1 AI disclosure | Partly | App. A and App. H "Who ran the jobs"; checklist pending |

## New problems

(sN = Nth sentence of the Conclusion; LN = Limitation N.)

**N1 BLOCKER (L1).** "a stricter frequency threshold (+8.12) bound[s] false alarms". A word is known when its Zipf frequency reaches the threshold (App. B), so at 2.0 more rare real words can be flagged: a stability check, not a bound. App. B says the AR rates bound false alarms "on fluent text". Fix: "The AR model's rates bound false alarms on fluent text, not on degraded outputs, and say nothing about recall; a higher frequency threshold moves the contrast to +8.12."

**N2 MAJOR (s3; abstract l.7; intro).** "almost all remaining breaks fall on words with no pieces committed together (we read this as pieces committed out of order, a hypothesis)". The 98.8% is nearly by construction (ONE-PER-WORD co-commits 0.3% of words), and Section 5 finds out-of-order words hold only 46.6% of these breaks. Fix: add "out-of-order words hold 60.8% of the breaks at one token per step and 46.6% under ONE-PER-WORD, so about half stay unexplained."

**N3 MAJOR (s2).** "+7.75 more than the English rate" drops what Section 4, the abstract and the introduction say: both rates are multiplied by a similar factor (ratio 1.05 [0.64, 1.67]). Fix: "Four tokens per step multiply both rates by a similar factor, so the Spanish rate rises by +7.75 more ...".

**N4 MAJOR (s2; L2).** The Threshold result is for tau = 0.9 only (1.59 Spanish tokens per pass, against 3.53 at k = 4); L2's "not a deployed decoder" covers every tau. "The rise is +0.16" is the Spanish-minus-English difference; Table 4 gives the Spanish rise as +0.17 [-0.18, +0.50]. Fix: "at tau = 0.9 the same contrast is +0.16"; restore "We ran one tau and one window per model."

**N5 MAJOR (practice 3).** "0.42 ... against 2.53 for Threshold at similar tokens per pass": the rates pool three benchmarks, tokens per pass match only on MGSM (1.76, 1.71; IFEval 1.47 against 1.67; FLORES+ 1.18), and the cells ran on different machines. Fix: "on MGSM, at 1.76 and 1.71 tokens per pass, PARD breaks 0.21 Spanish words per 100 against 0.87 (Table 15; different machines)"; add it to L6.

**N6 MINOR (s7).** "nine of the ten" counts Telugu (2.5% accuracy, dropped from Figure 4) but discounts Swahili; Spanish's 0.45 against 0.42 has no interval. Fix: "eight of the nine languages with usable outputs (point estimates)".

**N7 MINOR (consistency, wording).**
- One widening range everywhere (L2R, +10.0 to +15.0), "on MGSM"; abstract l.5 lacks "exploratory".
- s3: add k = 2, "predicted", MGSM and IFEval.
- L7 "[-2.5, +5.0]" is Spanish accuracy; the conclusion uses the interaction [-2.0, +5.5]. Name which.
- L9: "only wall-clock comparison with an AR model" (Table 6 has another timing).
- L5 generalises from one pair: "one rerun moved it 2.0 points".
- Practice 1 is circular: "since English-only evaluation would miss both the word breaks and the wider gap".

## ARR rule

No new experiment, figure or method; every number is reported elsewhere. But +8.12 (Table 13), 86.7% (App. E) and 1.00/0.69, n = 48 (Table 21) appear in no main section, while the CFP limits the section to "the work presented in the main content". Fix: one clause each in Sections 4, 5 and 3, or pointers only.

## Soundness and readability

Sound except N1 to N5; honest, but paragraph 1 gives a dozen numbers before any point. Opening: "Under confidence-ordered decoding Fast-dLLM v2 breaks more Spanish than English words at every parallelism we ran, and committing from the leftmost masked position brings Spanish close to its AR source model. The Spanish MGSM accuracy gap behaves differently: it is already 18.5 points with one token per pass. Every word-form result rests on a detector that awaits human validation."

## Scores

| Criterion | Round 1 | Round 2 |
|---|---|---|
| Soundness | 2.5 | 3.5 |
| Contribution | 3 | 3.5 |
| Experimental design | 3 | 3 |
| Handling of limitations | 2.5 | 3.5 |

Would move: the Swahili clause to Section 7; s1's 2.36/0.14 (already in abstract and introduction).
