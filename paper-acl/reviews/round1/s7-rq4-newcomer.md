# Section 7 (RQ4) — Newcomer review

**Summary (five lines)**
1. The first half (eleven languages) is readable, but "AR mode" is never described as a procedure, so a newcomer takes "same weights" on trust and cannot say what differs between the two modes.
2. Figure 4 panel (a) reads well on its own; panel (b) has a caption that contradicts the plot ("English commits the most", but Swahili sits higher) and gives no reason why Spanish and English are coloured.
3. The fine-tune half reports gains in tokens per pass clearly, but its headline "at the same accuracy, in both languages" is stronger than the two checks the authors registered, and the files show that neither check passed (details in section 8).
4. The section leaves out the paper's own outcome, word form, and the files hold it: M2 does not raise Spanish word breaks. That one sentence would tie Section 7 back to Sections 4–6.
5. Unlike Sections 4–6, no paragraph states a hypothesis, a refutation rule or a registration status, and the "remedy" is tested where the problem is smallest (Spanish), not where Figure 4b puts it (Bengali).

Scope: I read Sections 1–8, the appendix, Figure 4 (PNG and page 9) and Table 6 (page 8). Most points below are reader impressions. A few rest on files I opened to see whether a newcomer's suspicion holds. Those carry the tag **[file]** and the path.

---

## 1. The five questions of the task, answered directly

**Can I say what "AR mode" and "diffusion mode of the same weights" mean, and why that gives a clean comparison?**
Only partly. Section 2 says NLD "trains one set of weights with AR and diffusion objectives jointly, so the same model runs in either mode", and Section 3 says "one set of weights gives an AR decoder and a diffusion decoder". I learn that the weights are shared. I do not learn:
- what the AR mode does per pass (one token, left to right, like an ordinary LM? causal attention?). I could only infer "one token per pass" by noticing that AR passes per answer (298, 241, …) look like answer lengths in tokens;
- how the AR mode differs from \ltr in diffusion mode, which also commits one token per pass at the leftmost position. Table 5 lists "NLD, AR" and "NLD, L2R" as separate rows, and a newcomer will ask what separates them;
- why this matters. The contrast that makes it clean is Section 6, where \fdv and \qwen differ because the conversion changed the weights. Here only the decoding procedure changes, while the weights, tokenizer and training data stay the same. The section says "with the weights held fixed" and stops there.
It should also say what the comparison does *not* isolate: PARD differs from the AR mode in attention inside the block *and* in committing several tokens per pass. Table 5 separates the two for es/en only (the L2R row).

**Can I read both panels of Figure 4 without the text?**
Panel (a): yes, mostly. Panel (b): the axes are readable, but I cannot tell what the x axis measures exactly (tokens of what?), why two languages are coloured, or what to conclude, and the caption's reading is contradicted by the Swahili point. Details in section 6.

**Do I understand M0, M1, M2 and what the tokens-per-pass gain means in practice?**
I understand M0/M1/M2 after the second reading. M0 is defined last, and "the standard masked-diffusion loss" and "a loss on PARD states" are never spelled out. On "in practice": the text never turns +0.81 tokens per pass into passes or time in one sentence. Table 6 does it implicitly (109.3 → 84.9 passes, i.e. 22% fewer, and 0.86 of the time when merged), but the reader has to compute it. I also had to guess what "merged into the weights" means.

**Is it clear what has been shown and what has not?**
For the eleven languages: half clear. "We see no language in which diffusion decoding costs this model accuracy" is an absence-of-evidence statement made with intervals up to 14 points wide. For the fine-tune: the "What this does not show" paragraph is good, but it omits the most obvious alternative, lowering τ for M0. The headline paragraph also says "accuracy does not move" in both languages, while the registered checks say otherwise (section 8).

**Does the section feel like part of the same paper as Sections 4–6?**
Not yet. It changes the model, the outcome (no word form), the cost measure (passes per answer and "token cost" instead of passes per word and multi-token words) and the reporting style (no hypothesis, no margin, no registration status). The RQ title is the only one that is not a question. See section 9.

---

## 2. Terms used before they are defined (or never defined)

| Term | Where it first matters | Problem | Fix |
|---|---|---|---|
| AR mode / diffusion mode | §7 Question; Fig. 4 titles | Never described as a procedure (see §1 above) | One sentence in §7 Question (rewrite in §10) or in §3 Models: "In AR mode the model writes one token per forward pass, left to right; in diffusion mode it fills 32-token blocks and PARD picks which positions to commit." |
| token cost | Fig. 4 caption, heading "Token cost predicts…" | Only Table 2's caption says how it is measured, and it calls it "token count of the MGSM questions". The figure calls it "token cost of the language". | Define in §7: "the tokens that the MGSM questions need with NLD's tokenizer, divided by the English ones (250 parallel questions per language)". Add why it is used here instead of the multi-token-word share of §1–§4: word boundaries do not exist in Chinese, Japanese and Thai. |
| the saving / ratio of passes | heading "The saving…", "The ratio of passes is 0.42" | "Ratio" of what to what, and which direction is good? | "the ratio of PARD passes to AR passes per answer (lower = larger saving)" |
| length cap | "55.0% of the PARD outputs reach the length cap" | The cap value (512 tokens for MGSM) appears nowhere in the paper | State it in §3 Decoding or here. |
| standard masked-diffusion loss | "M1 trains with the standard masked-diffusion loss" | Not defined in §2 | "mask a random share of each block and predict the masked tokens" |
| the loss M2 uses on PARD states | "M2 also trains on the states that PARD produces" | The text says which *states*, not which *loss*. The factsheet (`reviews/methods-factsheet.md` §9) says the PARD branch uses Nemotron's self-speculation loss (LK-hybrid plus CE). **[file]** | Name the loss and its source. "In the spirit of" does not tell me what was borrowed from Najafgholizadeh. |
| merged into the weights | "the adapter helps only once merged" | Jargon for a non-LoRA reader | "added into the base weights, so decoding needs no extra matrix products" |
| scaling the confidence of M1 by a constant | "What this does not show" | I could not tell what was scaled or why it matters | "multiplying M1's logits by 1.3 before the softmax, which changes no token but lets more positions pass τ" (this is what `src/dllm_planners/models/nemotron.py:124-134` does **[file]**) |
| the threshold | "as the threshold varies" | τ of PARD was defined in §2, four pages earlier | Write "τ" and recall that it is 0.9 throughout. |
| parallelism | Fig. 4b title | Used as a quantity, never defined as one | "Tokens per pass" |
| M0 | defined after M1 and M2 | Read-order problem | Define M0 first. |

---

## 3. Sentences I had to read twice, with rewrites

1. Heading "The accuracy of the AR mode, in every language." I first read it as "here are the AR accuracies". It is a claim with the verb missing.
   → "PARD keeps the accuracy of the AR mode, within wide intervals."

2. "One interval excludes zero, Japanese at +6.0 [+1.0, +11.0]; with eleven comparisons and no correction, one such interval is what chance alone would often produce."
   → "Only Japanese has an interval that excludes zero, and it favours PARD (+6.0 [+1.0, +11.0]). With ten comparisons and no correction, one such interval turns up by chance about two times in five."
   (1 − 0.95^10 ≈ 0.40. "Eleven" includes Telugu, which the next sentences drop.)

3. "In Telugu the two modes score 2.5% and 3.0% and stop after 54 and 38 forward passes on average, so the comparison says nothing about decoding."
   I had to work out that 54 passes means an answer of about 54 tokens, against about 300 elsewhere.
   → "In Telugu the model barely answers: both modes solve under 3% of the problems and stop after about 50 tokens, against about 300 in the other languages. Both modes sit at the floor, so the comparison says nothing about decoding."

4. "In Swahili 55.0% of the PARD outputs reach the length cap." There is no reading, and the AR accuracy (10.5%) is not given. I only understood why this matters once I saw that Swahili is the top point of Figure 4b.
   → "Swahili is close to the floor too: the AR mode solves 10.5% of the problems, its answers average 424 tokens against a 512-token cap, and 55.0% of the PARD answers reach the cap. Its tokens per pass partly measure text that runs to the cap (hypothesis; we did not inspect the outputs)."

5. The eight-number list "PARD commits 2.43 … in English, 2.29 in Spanish, 2.14 in French, … 1.51 in Bengali." I cannot hold eight numbers in mind, and the figure already shows them.
   → "PARD commits 2.43 tokens per pass in English and 2.29 in Spanish. The other languages with usable accuracy fall between 1.93 and 2.16, and Bengali is the lowest at 1.51 (Figure 4b)."

6. "An English answer takes 125 forward passes with PARD against 298 in AR mode; a Spanish one 108 against 241." A careful reader then notices that Spanish answers take *fewer* passes than English ones in both modes, which seems to contradict the heading "the saving depends on the language".
   → Add first: "Answers differ in length across languages (241 tokens in Spanish, 298 in English, in AR mode), so we compare the ratio of PARD passes to AR passes, which divides the length out."

7. "…-0.40 over the eight languages left when Bengali and Swahili are also set aside." No reason is given for setting Bengali aside. Swahili had a caveat; Bengali did not.
   → "…and −0.40 without the two extreme points, Bengali and Swahili."

8. "We report the tendency and do not claim a law; Fayyaz et al. (2026) found a correlation of similar size with another model and no control for accuracy." Fayyaz's r is +0.65 (§2) and ours is −0.66. A newcomer needs to be told the sign flips because their y axis is passes per token, the inverse of ours. "Similar size" also compares against the 11-language value, which includes the Telugu point the section dismissed. See the rewrite in §10.

9. "M2 also trains on the states that PARD produces, blocks revealed up to a frontier and masked to its right, in the spirit of training for the sampler one runs." The apposition and "in the spirit of" made me read it three times.
   → "M2 spends half of its training blocks on that loss and half on the states PARD visits during decoding: a block revealed up to a frontier and masked to its right. Training on the states of the decoder one runs follows Najafgholizadeh (2026)."

10. "The adapters leave the AR mode untouched: 96 of 96 AR outputs are identical with and without them." As a reader this surprised me: how can adapters on the attention and FFN projections not change the AR outputs? The gate file says why: the adapters are never called in AR mode (`analysis/numbers_ftes.py:405`, pattern "with 0 LoRA calls in AR") **[file]**. So the identity holds by construction, and the 96/96 confirms the code, not something the training learned.
    → "We apply the adapters only in diffusion mode. A check confirms that the AR outputs do not change (96 of 96 identical)."
    That raises a follow-up the text should answer: once the adapter is *merged* into the weights (the only setting where it saves time), does the AR mode change? If yes, the merged model gives up the "same weights" property that motivated using NLD.

11. "A quarter of the data, 1.5 million tokens, already gives M2 +0.68 of its +0.81." I read this as a separate run on 25% of the data. The registry note says it is the checkpoint after 25% of the training *updates* of the same run (`ft.curve.m2.p25.dtpf.est`: "M2 checkpoint at 25 % of the training updates") **[file]**. The appendix heading "Data size" says the same thing as the main text, and both are misleading.
    → "After a quarter of the training updates (1.5 million tokens seen), M2 already gains +0.68 of its final +0.81."

---

## 4. Missing steps in the argument

1. **Why NLD, and why the AR mode is the right control.** One sentence connecting to Section 6: \fdv has no AR mode with its own weights (its control \qwen differs by the conversion), while NLD does.
2. **The hypothesis for the cross-language saving.** The Question asks whether the saving is the same everywhere, but no direction or reason is given. The obvious one is Fayyaz et al.'s "double multilingual tax" (more tokens per word, and also more passes per token). §2 promises exactly this test ("We add an AR control with the same weights and compare languages at matched accuracy (Section 7)"). Section 7 should open with it and close by saying whether it held. At present Fayyaz appears only in the last sentence, as a comparison.
3. **What would refute "no accuracy loss".** Section 6 used a relevance threshold of 2 points. Section 7 uses none, so "we see no language in which diffusion decoding costs accuracy" cannot fail. State the smallest loss each interval rules out.
4. **Why should a fine-tune raise tokens per pass?** The missing step: PARD commits a frontier run only while each position passes τ = 0.9, so a model that is more confident at the frontier commits longer runs. Training diffusion mode on the AR mode's own answers should sharpen that confidence (hypothesis). Without this the remedy reads as a recipe without a reason.
5. **What the remedy remedies.** The first half finds the smallest saving in Bengali (0.70) and Telugu. The fine-tune is trained on Spanish, whose saving (0.45) is close to English (0.42), and it raises English about as much as Spanish (+0.72 vs +0.81). So it is a general speed-up, not a fix for the language effect. The Conclusion's "the saving in forward passes shrinks in languages that cost more tokens, although a small fine-tune recovers part of it" implies the opposite. Say plainly: not tested in Bengali, and it does not narrow the Spanish–English difference in tokens per pass.
6. **M0 against the Figure 4 PARD cell.** M0 is "the model without adapter", i.e. NLD with PARD. Yet Table 6 gives M0 83.5% Spanish accuracy and 2.27 tokens per pass, while Figure 4, Table 5 and Table 8 give NLD-PARD 85.5% and 2.29 for the same benchmark, decoder and batch size. The registry shows these are two separate runs (`ft.acc.m0.es` from `results/ft-es/checkpoint-1/…`, `nld.acc.pard.es` from `results/nemotron/checkpoint-1/…`) **[file]**. A reader who compares the tables will stop here. One sentence is needed: "M0 is a separate run of the same configuration; it differs from the PARD cell of Figure 4 by 2.0 points (batch composition, Appendix D)". Say what the cause is, or that it is unknown.
7. **Passes are not time.** The section reports passes for eleven languages and time only for the fine-tune. A newcomer will read "0.42 of the passes" as "2.4× faster". Appendix D shows that the wall-clock advantage of diffusion decoding shrinks with batch size, and a diffusion pass over a 32-token block need not cost the same as an AR pass. One clause would prevent the misreading.

---

## 5. Paragraph-by-paragraph audit of results

| Paragraph | Question | Hypothesis | Refutation stated | Result with interval | Reading |
|---|---|---|---|---|---|
| Accuracy of AR mode | Yes (in Question) | No (direction implied by Section 6 only) | No margin | Range plus one interval (Japanese); the other nine intervals only in the figure | "We see no language in which diffusion decoding costs this model accuracy". Absence of evidence with intervals up to 14 points wide (Bengali [−10.0, +4.0]). Reword to "cannot detect a loss; losses up to 4.5 (English) to 10 (Bengali) points are not ruled out". |
| Saving depends on language | Yes | Missing (Fayyaz's double tax belongs here) | No | Point estimates only. The figure has bars on tokens per pass; ratios have none | Heading only. Add the reading: the AR control shows that only part of the cost is the tokenizer's. |
| Token cost predicts loosely | Implicit | Fayyaz, but only at the end | No | r without interval. My Fisher-z approximation **[computed by me, not in the paper]**: ten languages r = −0.44, 95% about [−0.84, +0.26]; eight languages −0.40 [−0.86, +0.42]; only the eleven-language −0.66 [−0.90, −0.10] excludes zero, and it includes Telugu | "We report the tendency and do not claim a law". Too generous: with Telugu set aside, the data do not show a tendency distinguishable from none. |
| Remedy (setup) | Yes ("Can a small amount of training raise…") | Mechanism missing (§4.4) | Missing: the fine-tune had two registered checks with a 5-point margin (Appendix A; factsheet §8: Q2 and Q3), and the section never mentions them | n/a | n/a |
| Tokens per pass rise | Implicit | — | — | Spanish tpf and accuracy with intervals. English tpf and accuracy without intervals (the files have English accuracy −2.0 [−6.0, +2.0] **[file]**) | "Accuracy does not move" and the heading "at the same accuracy, in both languages" overstate both the intervals and the registered verdicts (§8) |
| What this does not show | — | — | — | M1 with sharper softmax at −1.0 [−6.0, +4.0] from M2; FLORES −0.59 [−0.92, −0.27] | Good paragraph. It is missing M0 at a lower τ, the registered verdicts, and a reading of −0.59 chrF++ against the 1-point threshold Section 6 used |

---

## 6. Figure 4

**Panel (a), "Accuracy against the AR mode".**
- Readable without the text: the x label "PARD minus AR, MGSM accuracy (points)" and the zero line are clear.
- Missing: (i) the languages appear in order of token cost (that is how `analysis/figures.py:189` sorts them **[file]**), but nothing says so. Add "(ordered by token cost, as on the x axis of b)". (ii) There is no direction cue. Add "← AR better | PARD better →" under the axis. (iii) The base accuracy is hidden. A difference of +1.0 in Swahili (AR 10.5%) and −1.0 in English (AR 90.5%) look alike but mean different things. Put the AR accuracy in the tick label, e.g. "Swahili (AR 10.5%)".
- The caption's reading, "only Japanese has an interval that excludes zero", is half a reading. Add "and it favours PARD; no interval excludes zero on the side of a loss, but most span 9–14 points."
- The caption does not name the extractor. Section 3 promises that each table says which one it uses, and the figure should do the same ("final-answer extractor").

**Panel (b), "Parallelism against token cost".**
- x axis, "Tokens for the same question, relative to English": I understood it as the token count of the MGSM question in that language divided by the English count. "The same question" carries the meaning (parallel text). The caption then calls it "the token cost of the language", which is vaguer. Use one name and define it once: "tokens of the MGSM question with NLD's tokenizer, relative to English".
- y axis, "Tokens committed per forward pass": it does not say that this is under PARD. Say that the AR mode is 1.0 by construction (below the axis floor of 1.4), so every point is a saving over AR.
- **The caption contradicts the plot.** "English commits the most" is false in the figure: Swahili (2.52) sits above English (2.43). "Thai breaks the trend" is true, but Swahili breaks it more. Either drop Swahili from the panel as Telugu was dropped (AR accuracy 10.5%, 55% of PARD outputs capped), or mark it with a distinct hollow or × marker and add to the caption: "Swahili (hollow) is near the accuracy floor and over half its PARD answers hit the 512-token cap."
- Why Spanish and English are coloured and the rest grey: there is no legend and the caption says nothing. Add "Spanish and English, the pair of Sections 4–6, in colour."
- What to conclude: the caption should carry the reading of the correlation paragraph: "Tokens per pass tend to fall as token cost rises, but over these ten languages the correlation (−0.44) is not distinguishable from zero."
- Title: replace "Parallelism" with "Tokens per pass".

**Grayscale.** From the colours in `analysis/figstyle.py` **[file]** (luma I computed): English is a hollow ring (stroke luma ≈ 134), Spanish a filled dark circle (≈ 72), the other languages filled circles (≈ 107). English is easy to tell apart because of the shape. Spanish and the rest differ only in shade, by about 35 luma steps on the same filled marker. The labels keep every point identifiable, but the Spanish highlight almost disappears in print. Fix: draw the other languages lighter (e.g. #a6a6a6) or smaller, or give Spanish a square marker. If a square is used, keep it consistent with Figures 2–3.

**Proposed caption.**
> NLD-3B on MGSM, PARD (τ = 0.9) against the AR mode of the same weights; 200 items per language, final-answer extractor, 95% paired bootstrap intervals. Spanish and English, the pair of Sections 4–6, in colour; Telugu, where both modes solve under 3%, is left out. (a) Accuracy difference, languages ordered by token cost. Only Japanese has an interval that excludes zero, and it favours PARD; the intervals cannot rule out losses of 4–10 points. (b) Tokens committed per forward pass (AR mode: 1.0) against the tokens the MGSM question needs relative to English. English and Spanish commit the most among languages with usable accuracy and Bengali the fewest. Swahili (hollow; AR accuracy 10.5%, 55% of PARD answers at the 512-token cap) and Thai sit off any trend.

---

## 7. Table 6

- **Readable without the text?** Mostly. The row labels say what M0/M1/M2 are, and the column groups are clear. Missing: n (200 items per language), τ = 0.9, batch size 32, the fact that "Passes" is per answer, why M1's time is "--" (not timed), and intervals on the M2 − M0 row. Other result tables in the paper (Tables 3 and 5) print intervals in the difference row. The files have them: Spanish tpf [+0.74, +0.88], Spanish accuracy [−4.0, +4.5], English accuracy [−6.0, +2.0] **[file]**.
- **The registered comparison is absent.** The appendix says the registered fine-tune comparison is M2 against M1, yet the table has only an M2 − M0 row. Add an M2 − M1 row: tpf +0.34 [+0.28, +0.40], Spanish accuracy 0.0 [−5.5, +5.0] (`results/ft-es/checkpoint-1/tables/report-20261205T183436Z/q2.csv`) **[file]**.
- **Caption reading overclaims.** "The adapters raise tokens per pass in both languages at unchanged accuracy." Change to "…with accuracy changes that the intervals cannot distinguish from zero (Spanish +0.5 [−4.0, +4.5], English −2.0 [−6.0, +2.0])".
- **Placement.** Table 6 floats to the top of the right column on page 8, in the middle of the "saving" paragraph, before the reader has met M0–M2. If the float cannot move, the caption should define M0–M2 fully on its own. It nearly does already; add "fine-tuned with low-rank adapters on 6.1M tokens of the model's own Spanish AR answers".
- **"Time" column.** A single cell (0.86) with no n and no interval. The registry note says "200 items in 7 frozen batches, 2 timed passes; no CI published" **[file]**. Say "mean of two timed passes" in the caption, as Appendix G does.

---

## 8. What has been shown and what has not: the fine-tune

These are the points where I went from reader to files, because the headline "Tokens per pass rise at the same accuracy, in both languages" made me ask what the registered checks said. The appendix states that two checks were registered (M2 against M1; English against M0), and Section 7 does not report either. From `results/ft-es/checkpoint-1/tables/report-20261205T183436Z/` **[file]**:

| Registered check (δ = 5 points) | Numbers | Verdict in the file |
|---|---|---|
| Q2: M2 vs M1, Spanish: more tokens per pass, accuracy lower bound ≥ −5 | tpf +0.34 [+0.28, +0.40]; accuracy 0.0 [−5.5, +5.0] | `more_tpf_quality_loss_not_ruled_out` (`q2.csv`) |
| Q3: English, M2 vs M0: accuracy lower bound ≥ −5 | −2.0 [−6.0, +2.0] | `forgetting_not_ruled_out` (`mgsm-en_q3.csv`); M1 passes (`no_detectable_forgetting`, [−4.5, +3.5]) |

So by the authors' own registered rules, M2's English accuracy is "forgetting not ruled out", and the M2-vs-M1 test did not return "yes". The section's "What this does not show" is consistent with the first verdict in spirit, but it never states either verdict, and its headline and Table 6 caption say the opposite of the second. The fix is wording, not new runs:
- Heading → "Tokens per pass rise; an accuracy loss of up to 5–6 points is not ruled out."
- Report both registered verdicts in one sentence each, as Sections 4 and 6 do for theirs.

Also missing from "What this does not show": **that the adapters beat a lower threshold on M0.** Lowering τ is free and also raises tokens per pass. The pending sweep (H3) adds M0 at τ 0.6 and 0.55 (factsheet §8) **[file]** precisely to answer this. The text mentions the sweep but frames it only as M2 against M1. Add: "Nor have we shown that the adapters do better than lowering τ for M0; the pending sweep covers M0 as well."

The abstract ("gains tokens per pass from a small fine-tune"), the Introduction ("raises its tokens per pass from 2.27 to 3.08 at the same accuracy") and the Conclusion ("a small fine-tune recovers part of it") inherit the overclaim. They should carry "at accuracy within about 5 points" or similar wording.

**For the eleven languages**, "matches its own AR mode in eleven languages" (abstract and introduction) counts Telugu, which Section 7 says "says nothing about decoding", and it reads as equivalence while the intervals reach −10 points. Suggest "shows no detectable accuracy loss against its AR mode in ten languages (intervals of ±4–7 points)".

---

## 9. Fit with Sections 4–6

| Sections 4–6 | Section 7 | Suggested change |
|---|---|---|
| Titles are questions ("Does Parallel Decoding Damage Spanish More?", "Why?", "What Remains?") | "Eleven Languages and a Remedy" | "RQ4: Does the Saving Hold Beyond English, and Can Training Raise It?" |
| Each opens with a hypothesis and what would refute it | Neither half does | Rewrites in §10 |
| Registration status in the text ("registered", "not preregistered", "exploratory") | None. The appendix says the NLD paired differences were registered without decision labels, the correlations are exploratory, and the fine-tune had two registered checks | One clause per paragraph |
| Relevance thresholds (2 accuracy points, 1 chrF++) | None; −0.59 chrF++ and the accuracy differences are left unread | Read −0.59 against the 1-point threshold ("real and below the threshold", the same words Section 6 uses for +0.40) |
| Main outcome: word breaks | Absent, though the fine-tune files have it: Spanish word breaks per 100 words M0 0.22, M2 0.23, difference +0.01 [−0.09, +0.10] (`mgsm-es_differences.csv`, `broken_per_100`) **[file]** | Add one sentence: "Committing 3.08 tokens per pass at the frontier does not raise Spanish word breaks (+0.01 [−0.09, +0.10]), as Section 5 predicts for a frontier decoder." This is the strongest bridge back to the paper's thesis, and a reader of Sections 4–5 will ask for it. |
| Cost per word ("Report forward passes per word next to the score", Conclusion) | Passes per answer and tokens per pass only | For the fine-tune the files have passes per word (Spanish M0 1.29 → M2 0.96) **[file]**. For the eleven languages, say that a per-word measure is not defined for zh/ja/th. |
| Spanish–English side by side with a difference column | Eleven languages, no es–en difference | Fine for the first half. For Table 6, an es − en column of tokens per pass would show directly that the fine-tune does not narrow the gap (2.27 vs 2.40 before, 3.08 vs 3.13 after) |

The bridge sentence "Sections 4 to 6 compare two languages" is good. It needs a second sentence on why the model changes (only NLD has an AR mode with the same weights).

---

## 10. Proposed rewrites of the key paragraphs

The numbers are from the section, the registry or the files cited above. Bracketed items need the authors' confirmation.

**Question.**
> Sections 4–6 compare two languages with one converted model. NLD lets us widen the comparison without changing the weights: the same model can decode as an ordinary language model, one token per forward pass from left to right (its AR mode), or as a block diffusion model decoded by PARD. Any difference between the two modes therefore belongs to the decoding, not to the weights, the tokenizer or the training data, unlike \fdv and \qwen in Section 6. \citet{fayyaz2026diffusion} report that languages whose words take more tokens also need more diffusion passes per token, without an AR control and without holding accuracy fixed. We ask, over the eleven MGSM languages, (i) whether PARD loses accuracy against the AR mode and (ii) whether it saves the same share of forward passes in every language; if the pattern Fayyaz et al. report holds at matched accuracy, the share saved should fall as token cost rises. The paired differences against the AR mode were registered without a decision rule; the correlation with token cost is exploratory.

**Accuracy.**
> **PARD keeps the accuracy of the AR mode, within wide intervals.** PARD minus AR ranges from −3.0 to +6.0 points over the ten languages of Figure 4a. Only Japanese has an interval that excludes zero, and it favours PARD (+6.0 [+1.0, +11.0]); with ten comparisons and no correction, one such interval turns up by chance about two times in five. No interval excludes zero on the side of a loss, but 200 items per language cannot rule out a loss of 4.5 points in English or 10 points in Bengali. Two languages sit near the floor. In Telugu both modes solve under 3% of the problems and stop after about 50 tokens, so we leave it out. In Swahili the AR mode solves 10.5%, and 55.0% of the PARD answers reach the 512-token cap.

**Saving.**
> **The share of passes saved depends on the language.** In AR mode the model writes one token per pass, so its passes equal the length of the answer, which differs across languages (241 tokens in Spanish, 298 in English). We therefore compare the ratio of PARD passes to AR passes, where lower means a larger saving. PARD needs 0.42 of the AR passes in English (125 against 298), 0.45 in Spanish and 0.70 in Bengali (214 against 304), with no detectable change in accuracy in any of them. In tokens per pass (Figure 4b), English and Spanish commit 2.43 and 2.29, most other languages commit between 1.93 and 2.16, and Bengali commits 1.51. Fewer passes are not the same as less time: a diffusion pass processes a whole block, and Appendix D shows that the time advantage shrinks with batch size.

**Token cost.**
> **Token cost predicts the saving only loosely.** We measure a language's token cost as the tokens its MGSM questions need with NLD's tokenizer, relative to English. The questions are parallel, so the ratio reflects the tokenizer and not the answer. Over the ten languages of Figure 4, the Pearson correlation between token cost and tokens per pass is −0.44 [interval], and −0.40 without the two extreme points, Bengali and Swahili. It reaches −0.66 only with Telugu, which we set aside above. Thai costs almost twice the tokens of English and still commits 2.16 per pass. \citet{fayyaz2026diffusion} report r = +0.65 between tokens per word and passes per token (the inverse of our y axis) over 20 languages with another model. Our ten languages are compatible with a relation of that size and with none.

**Remedy (setup).**
> **A fine-tune for the decoder.** PARD commits a run of frontier positions only while each one passes τ = 0.9, so a model that is more confident at the frontier commits more tokens per pass. We ask whether a small fine-tune raises that confidence. We generated answers to 11,587 Spanish prompts with the AR mode of NLD, kept 7,206 (6.1 million tokens), and trained low-rank adapters \citep{hu2021lora} of rank 32 on them in diffusion mode. M0 is the model without adapter. M1 uses the standard masked-diffusion loss: mask a random share of each block and predict the masked tokens. M2 spends half of its blocks on that loss and half on the states PARD visits, a block revealed up to a frontier and masked to its right, with [name of loss, source]; training on the states of the decoder one runs follows \citet{najafgholizadeh2026mixft}. The adapters are applied only in diffusion mode, and a check confirms that the AR outputs do not change (96 of 96 identical). We registered two checks with a 5-point margin: M2 against M1 in tokens per pass at no larger accuracy loss, and the English accuracy of M2 against M0.

**Results.**
> **Tokens per pass rise; an accuracy loss of a few points is not ruled out.** On Spanish MGSM, tokens per pass go from 2.27 (M0) to 2.74 (M1) and 3.08 (M2); M2 − M0 is +0.81 [+0.74, +0.88], which cuts the passes per answer from 109 to 85. Spanish accuracy is 83.5% for M0 and 84.0% for M2 (+0.5 [−4.0, +4.5]). English, which the adapters never saw, rises from 2.40 to 3.13 tokens per pass, with accuracy 89.5% against 87.5% (−2.0 [−6.0, +2.0]). Neither registered check passes. M2 commits more tokens per pass than M1 (+0.34 [+0.28, +0.40]), but the accuracy interval against M1 reaches −5.5 points, and the English interval against M0 reaches −6.0. Spanish word breaks do not rise (0.22 per 100 words for M0, 0.23 for M2; +0.01 [−0.09, +0.10]), as Section 5 predicts for a frontier decoder. After a quarter of the training updates, M2 already gains +0.68 tokens per pass. Fewer passes become less time only with the adapter merged into the base weights: at batch size 32, M2 takes 0.86 of the time of M0 merged and 1.24 unmerged (mean of two timed passes over 200 items).

**What this does not show.**
> First, that the adapters beat a lower threshold. Sharpening M1's softmax (logits × 1.3), which changes no token and needs no training, brings it to 3.16 tokens per pass at −1.0 points from M2 [−6.0, +4.0]. Whether M0 at a lower τ reaches the same point is the pending sweep of M0, M1 and M2. Second, that the PARD-aligned loss beats the standard one: its registered check did not pass. Third, that the fine-tune narrows the language effect of Figure 4b. It was trained on Spanish, whose saving is close to English, it raises English as much, and we did not run it in Bengali. The gain also has a cost outside MGSM: on FLORES+ translation into Spanish, M2 − M0 is −0.59 chrF++ [−0.92, −0.27], real and below the 1-point threshold of Section 6.

---

## 11. AI-sounding prose

| Text | Why it reads as filler or formula | Replace with |
|---|---|---|
| "RQ4: Eleven Languages and a Remedy" | Catchy title; "remedy" promises a fix for something the fine-tune does not target | A question (see §9) |
| "A remedy: tune the model for the decoder it runs." | Slogan heading | "A fine-tune for the decoder" |
| "We report the tendency and do not claim a law" | Formulaic "X, not Y" contrast; "law" is a straw man | State the interval and what it allows |
| "in the spirit of training for the sampler one runs" | Vague attribution | Say what was borrowed |
| "The gain also has a price outside the task it was tuned on" | Stock metaphor | "The fine-tune costs 0.59 chrF++ on translation into Spanish" |
| "the comparison says nothing about decoding" | Fine, but it would read better with the reason (floor) up front | See §3.3 |
| "We see no language in which diffusion decoding costs this model accuracy." | Sounds like a finding; it is a non-detection | See §10 Accuracy |
| "Accuracy does not move" | Overstates an interval of ±4 points | "Accuracy is 83.5% against 84.0% (+0.5 [−4.0, +4.5])" |
| "The gain is not specific to Spanish." | Short and fine. Better to say what follows from it (it is a general speed-up, not a language fix) | Add the consequence |

---

## 12. Required changes, most important first

1. Report the two registered fine-tune checks and their verdicts (Q2 `more_tpf_quality_loss_not_ruled_out`, Q3 `forgetting_not_ruled_out`), and replace "Tokens per pass rise at the same accuracy, in both languages", "Accuracy does not move" and the Table 6 caption's "at unchanged accuracy" with interval-based wording. Carry the same change into the abstract, the introduction and the conclusion.
2. Fix the Figure 4 caption: "English commits the most" is contradicted by Swahili (2.52 > 2.43). Mark or drop Swahili, say why Spanish and English are coloured, define the x axis as question tokens relative to English, and state the reading of the correlation.
3. Define the AR mode as a procedure and say why sharing weights makes the AR-vs-PARD contrast clean, in the Question paragraph. Also state the expected direction (the double tax Fayyaz et al. report) and what would refute "no accuracy loss".
4. Add M0 at a lower τ to "What this does not show". Also say that the fine-tune was not tested where the saving is smallest (Bengali) and raises English as much as Spanish, so it is not a remedy for the language effect. Rename the heading and the RQ title.
5. Tie the section back to Sections 4–6. Add the Spanish word-break result of M2 (+0.01 [−0.09, +0.10]), read −0.59 chrF++ against the 1-point threshold, give the correlation intervals (only the Telugu-inclusive value excludes zero), and explain why M0 (83.5%) and the Figure 4 PARD cell (85.5%) differ for the same configuration.
