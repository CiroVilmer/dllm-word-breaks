# Round 2, Section 1 (Abstract, Introduction, Fig. 1): evidence check

1. All numbers match the registry (`check.py`: 3,986 entries, 0 problems). I re-derived 18 from the source files, and all match.
2. Round-1 BLOCKER and MAJOR items: 12 closed, 4 partly closed, none open.
3. New MAJOR: the abstract reads "the breaks that remain" as an order effect, but 53% of them fall on words committed in order.
4. New MAJOR: NLD's "no detectable change of the gap" holds on MGSM only. Its registered FLORES+ differences (Spanish -16.0 chrF++, English +1.7) are not reported.
5. Response items 1 and 9 report edits that are not in the text.

**Re-derived:**
- table42: 2.36 and 0.14.
- table37: +7.75 [6.50, 9.04], 1,625 pairs, SE 0.653.
- contrasts.csv: -4.73, -3.58, +4.5 and their intervals.
- 35.csv: 33.4 and 5.9.
- decomposition.csv: +15.0, +1.5, 0.09.
- mechanism.csv: 98.8 = 6,985 / 7,072.
- 60.8 = 2,212 / 3,641.
- Both manifests: 7,206.
- Recomputed from items.csv: Qwen 0.17 and 0.24; PARD 0.42, 0.09 and +0.33.
- +10.0 = 18.5 - 8.5.
- NLD: -0.5.
- T2_speed.csv, ratios and passes saved in all eleven languages: English 0.419 and 174; Swahili 0.418 and 246; the other nine have a higher ratio and save fewer passes.
- q2.csv and mgsm-en_q3.csv: the fine-tune verdicts.

## Closure

| # | Round-1 item | Status | Evidence |
|---|---|---|---|
| 1 | Swahili / fewer passes | closed | "not in Swahili"; Fig. 4 caption fixed |
| 2 | "harmless ... different words" | closed | "can corrupt any span" |
| 3 | "evidence ... from English" | closed | "how planners damage word form" |
| 4 | "eleven languages" | closed | "no detectable change" (see N2) |
| 5 | "registered in advance" | partly | Intro fixed, and k = 4 to k = 2 is listed as a deviation. Abstract: "fixed before the main runs" without "exploratory", which response item 1 claims is there |
| 6 | L2R/PARD merged | partly | Intro fixed. The abstract's "only from the leftmost masked position" fits L2R (0.21) but quotes PARD's 0.42. The machine clause of response item 9 is absent |
| 7 | placebo "removes none" | closed | -4.73 against the placebo |
| 8 | "does not restore accuracy" | closed | "no detectable change" |
| 9 | order stated as fact | partly | The intro says "hypothesis"; the abstract does not (N1) |
| 10 | co-commit claim | closed | "we expect" |
| 11 | fine-tune data and verdicts | closed | 7,206 prompts; both checks fail |
| 12 | "lies in the model" | closed | "not a cost of parallel commits" |
| 13 | release | partly | `results/*/items.csv` is gitignored |
| 14, 15 | citations at l.4 | closed | group1 log |
| 16 | Fig. 1 | closed | "picked by a search rule"; passes match the JSON |

## New problems

**N1 MAJOR.** Abstract: "The breaks that remain fall on words whose pieces were not committed together, which we read as an effect of commit order."
- The first clause is true by construction: under the rule, 0.3% of words have co-committed pieces.
- Out-of-order words hold 46.6% of the remaining breaks (3,298 of 7,072). In-order words hold 53.4% (10.2 per 100 multi-token words).
- The intro gives the k = 1 share (60.8%), and Conclusion l.6 repeats the abstract.
- Fix: "Under that rule, words committed out of order break 32.4 times per 100 against 10.2, which we read as a second mechanism (a hypothesis)." In the intro, give 46.6% (21.6% of words) next to 60.8%.

**N2 MAJOR.** Abstract l.10 and intro l.32: "no detectable change of the gap between its autoregressive and diffusion modes."
- MGSM only (-0.5 [-6.0, +5.5]).
- The Nemotron plan also registered FLORES+ (experiment A, T6). `T6_paired_differences.csv`, PARD minus AR: Spanish -16.01 [-17.67, -14.42] chrF++, English +1.75 [+0.89, +2.60]. L2R is similar.
- A label line is a plausible cause: in M0, 787 of 962 Spanish outputs open with one, and they score 48.85 extracted against 13.10 first-line. This stays a hypothesis because there is no extracted AR score.
- Fix: write "On MGSM" in both places, and report the FLORES+ rows in Table tab:app-langs.

**N3 MINOR.** Abstract l.8: "Committing runs of tokens from the leftmost masked position (PARD) lowers the Spanish rate to 0.42, +0.25 [+0.18, +0.33] above the AR source model's 0.17". Add the two-machine clause to the intro.

**N4 MINOR.** The abstract and intro give +10.0 to +15.0 (L2R only); Conclusion l.10 and Limitations 4 give +10.0 to +16.5. Use one range. "And it is present with one token per step" is redundant.

**N5 MINOR.**
- Abstract l.6: add "at two tokens per step" and "one predicted word".
- Intro l.26: the +4.5 is against plain Top-k on the other machine. Against the placebo it is +7.0 [-1.0, +14.5].

**N6 MINOR.** Intro l.24: mark it "(exploratory)" and give Threshold's 1.59 and 1.64 tokens per pass.

**N7 MINOR.** Intro l.32: "nine of the ten" includes Telugu, which is at floor (109 of 200 outputs without an answer). Write "eight of the nine above floor".

**N8 MINOR.** Intro l.33:
- Add "at a fixed threshold". M1 with scaled logits reaches 3.16, and M0 at a lower τ is pending.
- "Registered check" clashes with "never frozen" in Limitations 11.

**N9 MINOR.** The intro cites Fig. 1 for same-step independence, but its caption explains the break by slots that neighbours committed one pass earlier had fixed, which is an order effect. Caption: "commits 'sanc' and 'ada' together, without seeing each other, into the two positions left between tokens committed one pass earlier".

**N10 MINOR.** Intro l.6: "every masked position" should say "of the current block". Intro l.36: "rebuild each number" needs the per-item files.

## Cross-section

- **BLOCKER (self-contradiction).** Sec. 3 l.80, Sec. 4 l.24 and the Table 3 caption say "frozen preregistration". App. A says the header is "draft", the SHA is blank and "We cannot show a frozen version". Fix: "the preregistration (approved 2 November; no frozen commit recorded)".
- **MINOR.** The released table37.csv labels the pooled row "Yes" with `exploratory = false`, because the code flags only "failed validation" (table37.py l.530). App. A says "The code applies the plan".

**Would move:** intro l.29 to Section 5, and l.24 to Section 4.

No human has reviewed these findings.
