# Section 5 (RQ2): Newcomer review

**Summary.**
1. I can follow the main line (one-per-word halves Spanish breaks and the placebo does nothing, the frontier removes the rest). What I cannot follow is why each control exists, how a rule knows word boundaries before the word is written, and what no-adjacent-pair is supposed to show.
2. "Repairing word form does not repair the task" contradicts what I read two paragraphs later in Table 4, where the planner that repairs word form (the frontier) raises accuracy by about 11 points. The claim that survives is narrower: the Spanish–English accuracy gap does not close.
3. Table 4 does not read as a 2 × 2 square. The parallelism axis is hidden in planner names, and the table has no intervals. Two numbers the text cites cannot be found in it: −2.19 (the table gives −2.11) and 2.41 (the table gives 2.36), because they use a different pool of benchmarks.
4. "Order against parallelism" packs 13 estimates and 12 intervals into one paragraph. Most of them belong in a contrast panel of Table 4, and the text should keep about six.
5. Several readings are stronger than their intervals ("no more fragile", "only because", "at the accuracy of L2R", "nothing in the decoder is left to trade"). The machine caveat points to Section 3, which does not mention machines.

I read Sections 1–4, the appendix, Figure 3, pages 5–7 and Table 4 as a reader would. Where I checked a result file to see whether a number a reader needs exists, I say so in §10 ("Notes for the lead"). Those notes are outside the newcomer reading.

---

## 1. Terms used before they are defined (or never defined)

| Term | Where | Problem | Fix |
|---|---|---|---|
| "grouping rule" | Fig. 3 caption, Appendix E title | The section's text never uses the term: it says "variants of Top-k" and "filters the positions that a step may commit together". The caption then says "Each grouping rule". | In the first paragraph: "We call such a filter a *grouping rule*." |
| "the same word" for masked positions | l. 7 (`opw` "never commits two pieces of the same word") | The word does not exist yet when the rule runs, so how does the planner know that two masked positions belong to one word? Appendix E answers this (the model's current top prediction decides, with 86.7% token agreement in Spanish), but Section 5 never points there. I stopped reading at this point. | Add: "Because the words do not exist yet, the rules read word membership from the model's current top prediction (Appendix E)." |
| "pace" | l. 9 ("a slower pace alone") | The reader is not told that one-per-word changes the pace at all, or by how much. | "pace (tokens committed per step)". Say that one-per-word sometimes finds no second candidate and then commits one token. |
| "the real ones" (boundaries) | l. 10 | The boundaries are predicted, not real. "Moved away" does not say by how much (one position, Appendix A item 4 and Appendix E). | "word starts shifted one position to the right" |
| "floor" | heading l. 30, l. 34 | It is first the 3.91 that one-per-word leaves, then in "removes ... the floor with it" it seems to cover the 2.41 of k = 1 as well. Which floor? | Name it once: "the breaks that one-per-word leaves". |
| "the square" | l. 73, l. 76 | Used without definition. "Table 4 crosses the two choices of Table 1" assumes the reader maps four table rows onto a 2 × 2. | "the 2 × 2 square of order (confidence, frontier) × tokens per step (one, adaptive)" |
| "order effect", "parallelism effect" | l. 73–74 (and Background, with Makarov's numbers) | Never defined. I had to reconstruct that the order effect is the mean of (L2R − Top-k k=1) and (PARD − Threshold), and the parallelism effect the mean of (Threshold − Top-k k=1) and (PARD − L2R). | Define each as "the mean of its two steps" and say which steps. |
| "fragile" | heading l. 37 (and §4) | A metaphor for "break rate per multi-token word". | Use the measure in the heading, or define it once in §4. |
| "token identity across machines" | l. 77 | Points to Section 3, which never mentions two machines. The fact is in Appendix A (Deviations, item 5) and Limitations item 4. | Fix the cross-reference. |
| "faster" | l. 81 | Faster than what (L2R? Threshold?), and in what unit (forward passes or wall clock)? Appendix D shows that wall clock and forward passes disagree. | "commits more tokens per forward pass than L2R" |

## 2. The four grouping rules: do I understand what each one rules out?

| Rule | What I understood | What I could not tell |
|---|---|---|
| one-per-word | The treatment: in one step, at most one piece of any word. | How words are known in advance (see §1). Whether it still commits k = 2 by taking the next candidate (Appendix E says it skips and moves on, so yes, mostly). |
| no-adjacent-pair | A rule "that needs no word boundaries". | **What it is for.** It is not in the refutation sentence (l. 11), and the results paragraph reports −3.50 without reading it. My guess: pieces of one word are usually adjacent, so this rule blocks most same-word pairs without any word prediction, and it tests whether the result depends on the predicted-word rule being right. If that is the purpose, say so. Also say what its smaller effect (−3.50 against −4.92) means, and that the two intervals overlap. |
| random-paced | Pace control: same number of tokens per step as one-per-word, chosen at random. | That one-per-word slows the pace at all, and by how much. If the pace barely changes, a pace control is almost moot. |
| shifted-boundary | Placebo: the one-per-word machinery with wrong boundaries. | **What it rules out.** The text says "is a placebo" and stops. The missing sentence: "It keeps the mechanics and roughly the pace of one-per-word and changes only where words begin, so if it lowered breaks as much, the effect would come from blocking pairs in general, not from the word boundary." Also: does it actually run at the same pace? No tokens-per-pass number is given for any arm. |

**The refutation criterion is vague.** "The hypothesis fails if the placebo or the pace control lowers breaks as much as one-per-word." "As much as" has no margin and no named contrast. The direct test is the paired difference one-per-word minus control, and the text never reports it, although it exists in the results (§10). The reader also is not told that this test was not registered. Appendix A lists "the grouping-rule contrasts" as exploratory, but nothing in Section 5 says so, and "the hypothesis fails if" reads like a registered test.

**Why k = 2?** Section 4's registered test used k = 1 → 4. Why do the arms run at k = 2 only, and why on MGSM and IFEval but not FLORES+? One sentence for each.

**Rewrite of the design paragraph (l. 4–11):**

> **Question and design.** Section 4 showed that Spanish breaks more words as a confidence-ordered planner commits more tokens per step. Is it because two pieces of one word are committed in the same step? We test this with four *grouping rules*: filters inside plain \topk at $k = 2$ (\fdv, MGSM and IFEval) that skip a candidate position conflicting with one already chosen in the step. The words do not exist yet when a rule runs, so the rules read word membership from the model's current top prediction (Appendix E).
> \opw skips a candidate whose predicted word already has a piece in this step; it is the treatment.
> \nap skips a candidate next to one already chosen. It blocks most same-word pairs without predicting words, so it shows whether the effect survives without the word rule.
> \opw sometimes finds no second candidate and commits one token. \rpaced commits as many tokens per step as \opw would, drawn at random from the choice of plain \topk. If it lowered breaks as much, the effect would come from the slower pace, not from the word.
> \shifted is a placebo: it runs \opw on predicted word starts shifted by one position, so it keeps the rule and the pace and changes only where words begin.
> The word-boundary hypothesis fails if the paired difference between \opw and either control has an interval that contains zero. We did not register this test (Appendix A).

## 3. From "a floor remains" to "two mechanisms": can I follow the argument?

As written, the steps are:
1. One-per-word leaves 3.91 breaks per 100 Spanish words.
2. Top-k at k = 1 breaks 2.41, and it commits one token per step.
3. Therefore committing together cannot explain these breaks.
4. A confidence order may commit the end of a word before its beginning.
5. L2R removes the floor (0.06 / 0.34 / 0.22).
6. Conclusion, labelled as a hypothesis: two mechanisms.

The hypothesis label in step 6 is right and well placed. The missing steps:

- **The gap between 3.91 and 2.41.** If one-per-word removed all co-commit breaks, it should land near k = 1's rate. It lands 1.5 breaks per 100 above it. What explains that? Appendix E gives a candidate: the predicted word agrees with the final word for only 86.7% of Spanish tokens, so some same-word pairs slip through. In that case step 3 ("cannot explain them") is too strong, and "cannot explain most of them" fits better. Say which.
- **The order mechanism is inferred, not observed.** The only evidence is that L2R removes the breaks. But L2R changes the whole output, not only the order inside words. The direct test would be a count from the stored traces (Figure 1 shows they exist): of the words broken at k = 1, how many had a later piece committed before an earlier one? If that count is feasible, it is the single most persuasive addition to this section. If not, give the reason, and add the refutation: "If most breaks at k = 1 had their pieces committed left to right, this mechanism would be wrong."
- **Scopes change inside one paragraph.** The 3.91 and 2.41 are MGSM + IFEval, the L2R numbers are per benchmark (including FLORES+), and Table 4, on the facing page, gives 2.36 for the same k = 1 planner (three benchmarks). I compared 2.41 with 2.36 and thought one was a typo. Use one scope throughout, or state the scope at each number.
- **The AR reference is not used.** Table 4 shows that the AR model breaks 0.17 Spanish words per 100. L2R's 0.21 is at that level, which Appendix B calls the detector's false-alarm reference. That is the strongest sentence available for "the frontier removes the floor", and the paragraph does not use it.
- **The bridge from §4 is missing.** Figure 2a already shows about 2.4 Spanish breaks at k = 1, where no two tokens are committed together. A reader who noticed that in §4 is waiting for this paragraph, so say "this answers the k = 1 rate of Figure 2a".

**Rewrite (l. 30–35):**

> **What one-per-word leaves: order.** \opw still breaks 3.91 Spanish words per 100, and \topk at $k = 1$, which commits a single token per step, breaks 2.41 [2.05, 2.83] on the same MGSM and IFEval items (the level visible in Figure 2a). Most of these breaks cannot come from two pieces committed in the same step; the gap between the two rates may come from pieces that the predicted-word rule fails to group (Appendix E). We propose a second mechanism: a confidence-ordered planner can commit the last piece of a word before the first, so the ending is fixed before the model has chosen the word, and the beginning it writes later may belong to another word. If so, a planner that writes each piece after the one to its left should remove these breaks. \ltr breaks 0.21 Spanish words per 100 over the three benchmarks (Table 4), the level of the AR model (0.17), which we take as the false-alarm level of the detector. We conclude, as a hypothesis that these contrasts support and that we did not register, that two mechanisms break words: pieces committed together, and pieces committed out of order. [If available: In the stored traces, N% of the words broken at $k = 1$ had a later piece committed before an earlier one.]

## 4. Per paragraph: question, hypothesis, refutation, result with interval, reading

| Paragraph | Question | Hypothesis | What would refute it | Result with interval | Reading |
|---|---|---|---|---|---|
| An intervention on the word boundary | Implicit. RQ1 and RQ3 open with "Question"; RQ2 does not. | Yes | Yes, but vague ("as much as"), no margin, registration status not stated | n/a | n/a |
| The boundary matters; the pace explains little | Inherited | Inherited | **Not applied.** The paired one-per-word − control contrasts are not reported. | Spanish: yes. English: "no more than 0.16" with no baseline (0.42) and no statement that every English interval contains zero. | Only in the heading. No-adjacent-pair is left unread. "Explains little" for 1.34 / 4.92 ≈ 27%: say "about a quarter". |
| Repairing word form does not repair the task | Missing ("does word form drive accuracy?") | Missing ("if breaks caused wrong answers, one-per-word should raise accuracy") | Missing | Spanish intervals given. The baseline is missing (plain Top-k k = 2 solves 46.0% of Spanish MGSM, against 61.5% at k = 1), and English is not reported in the text. | **Overclaims.** "Both intervals contain zero" becomes "removing the first leaves the second". The MGSM interval reaches +11.5, so the data allow one-per-word to recover most of the 15.5 points lost from k = 1 to k = 2. One-per-word also removes about half of the breaks, not "the first". The heading then contradicts Table 4 (see §7). |
| A floor remains | Implicit | Yes, labelled as a hypothesis (good) | Missing | 3.91 without an interval; 2.41 with one; L2R without intervals; scopes mixed | Labelled correctly. The 3.91 vs 2.41 gap is not explained (see §3). |
| At the frontier a Spanish word is no more fragile | Implicit (follows the last sentence of §4) | Implicit | Missing | Intervals given | **Overclaims.** The heading asserts equality from intervals that contain one; the upper bounds (1.1, 1.3) allow Spanish words up to 30% more fragile. "Only because" is causal and absolute. The exploratory and upper-bound caveats of §4 are not repeated. |
| Order against parallelism | Missing ("does Spanish lose more accuracy to parallelism? does order matter more?") | Missing | Missing | Intervals given except English −0.06 | Partly given ("we cannot say ... on word form we can"). The referent of "on word form we can" is unclear (see §8). Exploratory status not stated. Caveat given but with a wrong cross-reference. |
| PARD keeps the parallelism | Missing | n/a | n/a | No intervals. "At the accuracy of L2R" is an equivalence claim; the interval is [−5.0, +2.5]. | Slogan ("nothing in the decoder is left to trade"). The useful reading, a bridge to §6, is missing. |

## 5. Sentences I had to read twice, with rewrites

1. l. 5: "If the breaks come from committing two pieces of one word in the same step, a planner that forbids it should remove them, and a planner that forbids something else should not."
   "It" and "something else" are vague. → "If breaks come from committing two pieces of one word in the same step, forbidding exactly that should remove them, and forbidding other pairs, or slowing down, should not."
2. l. 6: "each one filters the positions that a step may commit together." → see the design rewrite in §2.
3. l. 22–23: "lowers that by −4.92 [...]", "lowers it by −1.34". "Lowers by minus" is a double negative and reads as a rise. → Either "lowers it by 4.92 (95% interval 3.92 to 5.97)" or "changes it by −4.92 [−5.97, −3.92]". Pick one form for the whole paper.
4. l. 32: "Committing pieces together cannot explain them, and neither can it explain the rate of \topk at $k = 1$, which commits one token per step and breaks 2.41 words per 100 on the same items [2.05, 2.83]." The interval sits five words away from its number, and "neither can it explain" inverts the order. → see the §3 rewrite.
5. l. 33: "A planner ordered by confidence may commit the end of a word before its beginning, when the model has not yet fixed which word it is writing." → "A confidence-ordered planner can commit the last piece of a word before the first. The ending is then fixed before the model has chosen the word, and the beginning it writes later may belong to a different word."
6. l. 69: "Table 4 crosses the two choices of Table 1." → "Table 4 crosses order (confidence or frontier) with tokens per step (one, or as many as pass $\tau = 0.9$): \topk at $k = 1$ and \thr are ordered by confidence, \ltr and \pard by the frontier."
7. l. 72: interval placement is inconsistent within one sentence ("−9.5 points in Spanish [−16.0, −3.0]" vs "−1.0 [−5.0, +2.5]"). Put the interval directly after the number every time.
8. l. 74: "[−3.50, +0.26]". Every other value in the square sits on a 0.25 grid, so +0.26 looks like a typo. It is probably interpolation in the percentile. Round to the grid or say nothing, but do not leave a lone 0.26.
9. l. 75: "On accuracy we cannot say that Spanish loses more to parallelism; on word form we can." On word form, according to which number? In Table 4 the parallelism step on word form is tiny (Threshold − k=1: +0.17 Spanish, +0.01 English). The support is the registered contrast of §4. → "On word form it does, by the registered contrast of Section 4 (+7.75 [+6.50, +9.04])."
10. l. 81: "The planner that removes the word-form gap is also the faster one". L2R removes the gap more (+0.16 against PARD's +0.33), so "the planner that removes the gap" could be either one. → see the §8 rewrite.

## 6. Figure 3

**Can I read it without the text?** Mostly.
- Good: the shared x-label "Rule minus plain Top-k at k = 2"; the panel units ("per 100 words", "points"); the dark zero line; the role labels "(pace control)" and "(placebo)" under two rows.
- Missing on the figure or in the caption:
  - The baseline. I cannot tell that −4.92 is about half of 8.83, or that the English baseline is 0.42. The same holds for accuracy: plain Top-k k = 2 solves 46.0% of Spanish MGSM and 67.0% of English.
  - The scope of panel (a) (MGSM + IFEval), which appears only in the caption.
  - Role labels for the first two rows. Add "(treatment)" under one-per-word and "(no word rule)" under no-adjacent-pair.
  - The pace of each arm (tokens per pass). Without it the "pace control" label cannot be checked.
- The text cites Figure 3b for the IFEval accuracy result (−0.4 [−4.5, +3.5]), but panel (b) shows MGSM only. Either add an IFEval panel or drop "(Figure 3b)" from that clause.

**Grayscale.** Spanish is filled blue and English hollow orange, so the fill alone separates them in grayscale. The two languages are also offset vertically within each row, and the legend is clear. This works.

**Does the caption state the reading?** Yes, but two parts are off:
- "(a) ... respecting the word boundary removes Spanish breaks": it removes about half. The abstract says "about half", and the caption should too.
- "(b) no rule changes it by more than its interval": I do not understand this phrase. → "every interval contains zero, and the Spanish ones are 9 to 17 points wide."

**Proposed caption:**

> Four grouping rules inside \topk at $k = 2$ (\fdv), each minus plain \topk on the same items: paired differences with 95\% bootstrap intervals; filled = Spanish, hollow = English. (a) Word breaks per 100 words, MGSM and IFEval pooled (plain \topk: 8.83 in Spanish, 0.42 in English). \opw removes about half of the Spanish breaks, the pace control about a quarter as many, and the placebo's interval contains zero. (b) MGSM accuracy in points (plain \topk: 46.0 in Spanish, 67.0 in English): every interval contains zero, and the Spanish intervals are 9 to 17 points wide.

## 7. Table 4 as a 2 × 2 square

**Can I read it as a square?** Not without work. The four rows are labelled by order (Confidence / Frontier) and by planner name, but the second axis (one token per step vs adaptive) has no column. I had to go back to Table 1 to learn that Top-k k = 1 and L2R are "one", and Threshold and PARD are "adaptive". The tokens-per-pass column hints at it (1.00 vs 1.7–2.4), but only after you know what to look for. There are no intervals in the table, so every interval the text cites has to be taken on trust.

**Finding the cited numbers in Table 4** (my own arithmetic on the table cells):

| Text | Value | Derivable from Table 4? |
|---|---|---|
| PARD − Threshold, accuracy | +11.5 es, +10.5 en | Yes (63.5 − 52.0; 83.5 − 73.0) |
| PARD − Threshold, word breaks | **−2.19** es | **No.** The table gives 0.42 − 2.53 = **−2.11**. The text uses MGSM + IFEval; the table pools three benchmarks. The scope is not stated in the text. |
| PARD − Threshold, word breaks | −0.06 en | Yes (0.09 − 0.15) |
| Threshold − k=1 (parallelism, confidence) | −9.5 es, −3.5 en | Yes |
| PARD − L2R (parallelism, frontier) | −1.0 es, +0.5 en | Yes |
| Order effect | +7.25 es, +8.50 en | Yes, but only after I reconstructed the definition (mean of +11.5 and +3.0; mean of +10.5 and +6.5) |
| Parallelism effect, and its es − en | −5.25, −1.50, −3.75 | Yes, same caveat |
| All intervals | | No |
| Top-k k = 1 Spanish word breaks ("floor" paragraph) | **2.41** | **No.** The table says 2.36 (different scope). |
| L2R per benchmark | 0.06 / 0.34 / 0.22 | No (the table gives the pool, 0.21; per benchmark is in Appendix C) |
| PARD tokens per pass | 1.76, 2.25 | Yes |

**Other reading problems.**
- The difference columns flip direction: "en − es" for accuracy, "es − en" for word breaks. I understand why (positive = Spanish worse in both), but the caption should say so.
- "Order against parallelism" in the caption: "against" can mean "versus" or "crossed with". → "Order crossed with parallelism".
- The Qwen row has English breaks (0.24) above Spanish ones (0.17), and above L2R's English rate (0.06). A newcomer reads this as "the AR model malforms more English words than the dLLM", which looks like a bug. The caption should say this row gives the detector's false-alarm level (Appendix B).
- The caption's reading ("Moving to the frontier raises accuracy in both languages and removes the Spanish excess of word breaks") is good. It should also state what the table shows about the gap: the accuracy gap stays (+15.0 at k = 1, +18.5 with L2R, +20.0 with PARD). That is the result §6 builds on.

**Tension with the paragraph "Repairing word form does not repair the task".** Two paragraphs earlier I was told that repairing word form does not repair the task. Here the planners that repair word form (frontier) gain about 11 points of accuracy in both languages. A careful reader will think the section contradicts itself. What the data support is narrower:
(a) one-per-word, which halves the breaks, does not change accuracy detectably with 200 items;
(b) the frontier removes the breaks and raises accuracy equally in both languages, so the Spanish–English accuracy gap does not close.
Reword the heading to "Repairing word form does not close the accuracy gap", and move the paragraph after the square, where (b) can be shown.

**Proposed layout (full square, same data, table\*):**

```
                     Spanish                                   English
                 one/step  adaptive  parallelism step     one/step  adaptive  parallelism step
MGSM accuracy (%)
Confidence       61.5      52.0      −9.5 [−16.0, −3.0]    76.5      73.0      −3.5 [−7.5, +0.0]
                 (Top-k 1) (Thresh.)
Frontier         64.5      63.5      −1.0 [−5.0, +2.5]     83.0      83.5      +0.5 [+0.0, +1.5]
                 (L2R)     (PARD)
Order step       +3.0 [..] +11.5 [+3.5, +19.5]             +6.5 [..] +10.5 [+5.0, +16.0]
Effects (mean of two steps):  order  es +7.25 [+0.75, +13.50]  en +8.50 [+3.50, +13.50]
                              parallelism  es −5.25 [−8.75, −1.75]  en −1.50 [−3.50, +0.26]
                              parallelism, es − en  −3.75 [−8.00, +0.50]
Word breaks per 100 words (three benchmarks) and tokens per pass: same layout, second panel.
```

`analysis/numbers_exp1.py` already computes the order step at one token per step (`orderone` in `SQUARE_STEPS`), so the two "[..]" cells need no new run.

**Minimal alternative.** Keep Table 4 as it is, add a column "Per step" (one / adaptive), and add a lower block "Paired contrasts, MGSM accuracy (points, 95% CI)" with six rows: two order steps, two parallelism steps, two averaged effects, and columns es, en, es − en.

## 8. "Order against parallelism": is it too dense? How to split it

Yes, it is too dense. I counted 13 point estimates and 12 intervals in eight sentences, plus a citation and a caveat. I lost track of which step each number belonged to by the fourth sentence. Most of these numbers are cells of a 2 × 2 and belong in the table (§7). The text should keep only the numbers that carry the argument: the two averaged order effects, the es − en parallelism difference with its interval, and the word-break change.

**Rewrite (l. 68–77), assuming the square layout or the contrast block of §7:**

> **Order crossed with parallelism.** Table 4 crosses order (confidence or frontier) with tokens per step (one, or as many as pass $\tau = 0.9$) on MGSM; each step of the square changes one choice, and an effect is the mean of its two steps. Moving to the frontier raises accuracy in both languages, by +7.25 points in Spanish and +8.50 in English on average. Parallelism costs accuracy under confidence order and almost nothing at the frontier. Spanish loses 3.75 points more than English to parallelism, but the interval [−8.00, +0.50] contains zero, so 200 items cannot say whether Spanish loses more accuracy; for word form the registered contrast of Section 4 says it does. The frontier also lowers Spanish word breaks: from \thr to \pard by 2.19 per 100 words on MGSM and IFEval [−2.52, −1.89], against 0.06 in English. The English signs agree with those that \citet{makarov2026frontier} report for this model on GSM8K. None of these contrasts was registered, and the confidence cells ran on another machine than the frontier cells, whose outputs we have not compared token by token (Appendix A).

That keeps 6 estimates and 2 intervals. All the others are in the table.

**"PARD keeps the parallelism" (l. 79–81), rewrite as the bridge to §6:**

> **\pard keeps the parallelism.** On MGSM \pard commits 1.76 tokens per forward pass in Spanish and 2.25 in English, against 1.71 and 2.44 for \thr, and its Spanish accuracy is within [−5.0, +2.5] points of \ltr. The frontier thus repairs word form without giving up forward passes. It does not close the accuracy gap: English minus Spanish is +15.0 points with \topk at $k = 1$ and +18.5 with \ltr (Table 4). Section 6 asks where that gap comes from.

**"At the frontier ..." (l. 37–40), rewrite:**

> **At the frontier we detect no extra fragility per Spanish word.** Per 100 multi-token words, \ltr breaks 0.71 in Spanish and 1.27 in English, a ratio of 0.6 [0.3, 1.1]; for \pard the ratio is 0.8 [0.5, 1.3], against 2.2 and 2.4 under confidence order (Section 4). Both frontier intervals contain one, though they allow a Spanish word up to 1.3 times as fragile; within that bound, the Spanish excess of breaks at the frontier is what its larger share of multi-token words predicts. This analysis is exploratory, and the rates are upper bounds (Section 4).

(Side note from §4 that affects this paragraph: §3 defines a word break as a word of two or more tokens, so I could not see why §4 calls the per-multi-token rate an upper bound "because the numerator counts every broken word". One clause in §4 would fix this.)

## 9. AI-sounding prose

| Text | Problem | Rewrite |
|---|---|---|
| "The boundary matters; the pace explains little." | Formulaic two-part contrast heading. "Little" for a quarter is loose. | "The word boundary explains most of the drop; the pace about a quarter" |
| "Repairing word form does not repair the task." | Chiasmus slogan; overclaim (see §7) | "Halving word breaks does not change accuracy detectably" |
| "We report this as a result:" | Filler | Delete |
| "malformed words and wrong answers are two consequences of the planner, and removing the first leaves the second." | Slogan; stronger than the intervals | "With 200 MGSM items we cannot tell whether one-per-word changes accuracy; the interval reaches +11.5 points." |
| "A floor remains, and it is a matter of order." | Slogan heading that asserts the hypothesis the paragraph then labels as one | "What one-per-word leaves: order" |
| "Decoding at the frontier removes this possibility, and the floor with it." | Rhetorical flourish; causal | See the §3 rewrite |
| "On accuracy we cannot say ...; on word form we can." | Formulaic contrast with an unclear referent | See §5 item 9 |
| "One caveat applies:" | Filler | Delete, then state the caveat |
| "so nothing in the decoder is left to trade." | Slogan | See the §8 rewrite |
| "Spanish has more broken words only because it has more multi-token words." | Absolute causal claim from a ratio whose interval contains one | See the §8 rewrite |

All seven paragraph headings in the section are claims. Two of them ("no more fragile", "does not repair the task") claim more than the paragraph shows. Headings that name the test ("What one-per-word leaves", "Order crossed with parallelism") read less like slogans.

## 10. Notes for the lead (outside the newcomer reading; I opened these files to see whether the numbers a reader needs exist)

- **The direct tests of the refutation criterion exist.** `results/comparison-final/checkpoint-2/plots/data/contrasts.csv` has one-per-word − random-paced = −3.58 [−4.56, −2.60] and one-per-word − shifted-boundary = −4.73 [−5.98, −3.55] (Spanish, pooled, τ 1.5, 663 pairs). Reporting them would turn "as much as" into a test.
- **Tokens per pass of each arm exist.** `checkpoint-2/RESULT.md` (descriptive, es + en pooled): on MGSM, plain Top-k 1.874, one-per-word 1.850, random-paced 1.853, no-adjacent-pair 1.760, placebo 1.859. This supports calling the placebo pace-matched. It also shows that one-per-word barely slows the pace, so the reader should be told that random-paced lowers breaks by 1.34 at almost the same pace. That points to random choice of positions, not pace, which the label "pace control" hides.
- **English −0.06 is not "Spanish alone".** In `checkpoint-3/tables/pard_vs_threshold.csv` the English interval is [−0.12, −0.01], which excludes zero. "It lowers word breaks in Spanish alone" should read "by 2.19 in Spanish and 0.06 in English".
- **The machine caveat applies to Figure 3 too.** The registry notes for every `arm.*` key say that the arms ran on another VM than the k = 2 reference. The text states the caveat only for the square, and it cites Section 3, which does not mention machines.
- **One-per-word at k = 4 and 8 exists** (`checkpoint-3/RESULT.md`, descriptive, MGSM + IFEval Spanish). At k = 4: plain 10.51, one-per-word 3.52, random-paced 7.98. At k = 8, one-per-word is 0.76, below k = 1's 2.41. If that is right, the "floor" is not fixed, and the k = 8 value needs an explanation (degenerate outputs?) before the paper relies on "a floor remains". I did not check these numbers against the paper's scripts.
- **Registration.** The methods factsheet (§4, Q3b.1 and Q3b.2) lists one-per-word and its controls as registered in the main preregistration, with δ = 1 and Q3b.1 at k = 4. Appendix A of the paper lists "the grouping-rule contrasts" as not registered. One of the two must change, and Section 5 should state the status either way.
- **"Replicates" Makarov.** The reading log (`bib/group1-reading.md`, Surprise 7) says their +5.3 and −1.9 are GSM8K effects at a block of 128, beyond the training block of 32. "Agrees in sign with" is safer than "replicates".
- **Consistency with the intro and conclusion.** Section 5 correctly labels the two mechanisms as a hypothesis, but Introduction item 2 ("The cause is the word boundary and the order") and the Conclusion ("The cause is local") state them as fact.
