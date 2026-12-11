# Round 1 review: Abstract and Section 1 (Introduction). Role: Newcomer

Reviewer stance: an NLP researcher who has never worked on diffusion language models, reading
pages 1 and 2 as printed (`page-01.png`, `page-02.png`), with Sections 2, 3 and 5 opened only to
find where a term gets defined. Line numbers: `L` = line of `00-abstract.txt` or
`01-introduction.txt`; `PDF` = margin number on the page images.

## Summary (five lines)

1. Page 1 explains clearly why Spanish could differ from English (33.4% against 5.9% multi-token words). It does not explain what a diffusion LM does in a step: mask positions, a prediction for every masked position, a rule that keeps some of them, committed tokens that are final and stay in fixed positions. All of that waits until Section 2.
2. About a dozen terms that the findings depend on (commit, step against pass, decoder against planner, confidence order, frontier, placebo boundary, AR mode, word form/break) appear on page 1 and are defined on pages 2 to 5. "Decoder" names a decoding rule here, which clashes with the encoder–decoder meaning NLP readers expect.
3. Two sentences invite a wrong reading. "Repairing word form does not restore task accuracy" comes right after the frontier planner, which in fact raises MGSM accuracy by about 11 points in both languages (Table 4). "A left-to-right frontier … committing 1.76 tokens per pass" looks like it contradicts Figure 1's "L2R: one token per pass", because PARD is never named.
4. Figure 1 sits on page 2 and shows no masked positions. Its crop makes the correct row look ungrammatical, and the caption leaves out what the stored trace shows: Top-k had already committed "con" one pass earlier, so only two masked positions were left for a word that needs three tokens.
5. Only finding 1 gives an interval. Findings 2 and 3 use stronger words than the body does ("The cause is", "does not repair", "at the same accuracy", "eleven languages"), say nothing about which results were registered, and leave out the pace control and the k = 4 probe caveat.

---

## 1. The three questions, answered from page 1 alone

**What does a dLLM do at each step? Partly.** From page 1 I learn two things: several tokens are committed per forward pass, and tokens committed in the same pass are predicted without seeing each other (L7, PDF 039-041). I cannot reconstruct these five facts:
(a) the output starts as a fixed-length run of mask positions;
(b) each pass predicts a token for every masked position;
(c) a rule (the paper's "planner") picks which predictions to keep;
(d) a kept token is never revised;
(e) every token has a fixed position, so a word can only use the masked slots left between neighbours that are already committed.
Facts (d) and (e) are what make "sancada" possible. Without them a newcomer asks why the model does not fix the word in the next pass, or insert "ion" later. "Predicted without seeing each other" is also puzzling coming from AR models, where a token never sees later tokens either. The new part is that two tokens chosen in the same pass do not see each other's choice, and the sentence should say that.

**Why could Spanish differ? Yes.** L10 (PDF 044-047) is the clearest sentence on the page. It has two gaps:
- The abstract (L3) states 33.4% as a fact about Spanish. It is a fact about one tokenizer: Table 2 gives 49.1% for LLaDA-8B's. Add "with the tokenizer of our main model".
- L8 asserts that same-word commits are "risky" and cross-word commits "harmless" without saying why. "Harmless" also contradicts Section 2, which cites cross-word failures (Gu et al. 2018; Ghazvininejad et al. 2019; Kang et al. 2026). One sentence covering the mechanism, worded as an expectation, would close the gap (rewrite in §3, S14).

**What does Figure 1 show? Partly.** The contrast between a non-word and a word is clear. The mechanism is not: the figure shows no masked state, and its caption leaves out the event that caused the break (§6).

---

## 2. Terms used before they are defined

| Term | First use | Where defined | Fix |
|---|---|---|---|
| commit | Abstract L2 | Never defined; Sec. 2 PDF 113 uses it | Define at first use in the intro: "commit (write a token into a masked position; it is never revised)". |
| step vs. forward pass | Abstract uses both ("per forward pass", "per step", "same step") | Sec. 2 PDF 111 "Each step is one forward pass" | Say once on page 1 that a step is one forward pass, or use a single term on page 1. |
| decoder (= decoding rule) and planner | Abstract L2 "their decoders"; L11 "a decoder that commits"; L17 "belongs to the decoder"; L32 "the planner" | planner: Sec. 2 PDF 126 | Define "planner" in the intro and use it for the rule throughout. NLP readers take "decoder" to mean the decoder network. |
| confidence-ordered / ordered by confidence | Abstract L5; finding 1 heading | Sec. 2 PDF 130-131 | "a planner that commits the positions whose top prediction has the highest probability". |
| malformed word / word break / breaks / word form / non-word | Abstract L5, L7, L9; L11, L25, L28, L30 | Sec. 3 PDF 269-277 | Pick "word break", define it at first use: "an output word of two or more tokens that is not a word of its language (e.g. *sancada*)". Five names for one measure make the reader wonder if they are five measures. |
| left-to-right frontier / frontier | Abstract L7; finding 2 heading, L29 | Sec. 2 PDF 136-137 | Define it, and name both frontier planners (L2R and PARD). See S9. |
| placebo boundary | Abstract L6; L28 | Sec. 5 PDF 395-397 | "the same rule applied to word boundaries shifted to wrong places (a placebo)". |
| "keeps its parallelism" | Abstract L7 | Whose parallelism? The threshold planner is never mentioned in the abstract | "commits as many tokens per pass as Fast-dLLM v2's own threshold planner". |
| jointly trained model; its autoregressive mode; AR mode | Abstract L8; L19, L33 | Sec. 2 PDF 122-125 | "one set of weights trained to decode either one token at a time (AR mode) or by unmasking (diffusion mode)". |
| tokens per pass | L29, L33 | Sec. 3 PDF 285 | Mostly clear. Add an anchor: "(1 for an AR model)". |
| parallel items | L19 | Sec. 3 PDF 247 | "parallel" already means parallel decoding. Use "the same items in Spanish and English". |
| answer extractor | L32 | Sec. 3 PDF 257 | "depending on which of two rules reads the final number from the output". |
| Top-k, L2R, "any position" | Fig. 1 panel titles | Table 1 and Sec. 2 | Define in the caption; "any masked position in the block". |
| MGSM, FLORES+, IFEval | L19 | Sec. 3 | Add three words each: math word problems, translation, instruction following. |
| second language | L17 | none | It suggests L2 acquisition. Use "a language other than English". |
| language gap | L17 | Sec. 6 | "the accuracy difference between Spanish and English". |
| registered (in advance) | Abstract L4; L20 | Sec. 3 PDF 299 | "preregistered" is the familiar word. |
| Qwen2.5 tokenizer | L10 | L19 introduces Qwen2.5 later | "the tokenizer of Fast-dLLM v2 (that of Qwen2.5)". |

---

## 3. Sentences I had to read twice, with rewrites

**S1. Abstract L2.** "Diffusion language models commit several tokens per forward pass, and the evidence on their decoders comes from English."
The "and" joins two unrelated claims, and "decoders" is ambiguous. "Comes from English" also contradicts the intro's own citation of Fayyaz et al. (several languages, L16) and Section 2's Rivera et al. (seven languages).
> Diffusion language models (dLLMs) write text by filling masked positions, several per forward pass. Most of what is known about the rules that choose those positions was measured in English.

**S2. Abstract L4.** "We compare the two languages on three benchmarks with three models and contrasts registered in advance."
"With … models and contrasts" is a zeugma. "Three models" conflicts with Sec. 3, "Table 2 lists the four models".
> We compare the same items in Spanish and English on three benchmarks (math, translation, instruction following), with three dLLMs and the autoregressive model one of them was built from, and we preregistered the main contrasts.

**S3. Abstract L5 (and L26).** "Raising a confidence-ordered decoder from one to four tokens per step raises malformed words per 100 words by +7.75 more in Spanish than in English."
"Raising a decoder … raises … by +7.75 more" packs a difference of differences into one clause. Give the two rises first, then their difference (registry: `t37.pooled.rise.es` +8.21, `t37.pooled.rise.en` +0.46).
> When a planner that commits the most confident positions goes from one to four tokens per step, word breaks rise by 8.2 per 100 words in Spanish and by 0.5 in English (difference +7.75, 95% CI [+6.50, +9.04]).

**S4. Abstract L7, and the last sentence of finding 2 (L30). This is the most damaging sentence for comprehension.**
"A decoder that commits only at the left-to-right frontier removes the rest and keeps its parallelism, yet repairing word form does not restore task accuracy."
Read in order, "yet" attaches to the frontier planner, so I concluded that the frontier planner does not help accuracy. Section 5 says the opposite. PARD minus Threshold is +11.5 MGSM points in Spanish [+3.5, +19.5] and +10.5 in English [+5.0, +16.0]. The claim "repairing word form does not repair accuracy" comes from ONE-PER-WORD against plain Top-k (+4.5 [−2.5, +11.5] on MGSM). That interval does not support "does not repair" either: it allows a repair of 11 points.
> Forbidding two pieces of one word in the same step removes about half of the Spanish breaks, with no measurable change in task accuracy, and a placebo rule removes none. A planner that commits strictly left to right, several tokens at a time when the model is confident, removes the rest. It also raises MGSM accuracy by about 11 points, in English as much as in Spanish.

(Say which of these contrasts were registered; Sec. 5 says the mechanism reading was not.)

**S5. Abstract L8.** This sentence is about 50 words and reports three findings for two models; I had to parse it three times. "The remaining Spanish gap" is a gap in an outcome the abstract never introduced (accuracy). "Matches … in eleven languages" does not say in what, and Figure 4 shows ten (Telugu is uninformative). "Saves fewer forward passes" does not say than what.
> The planner does not explain the Spanish–English accuracy gap that remains. Converting an autoregressive model into a dLLM widened that gap. A model trained for both modes loses no MGSM accuracy against its own autoregressive mode in ten languages, but saves fewer forward passes in languages other than English.

**S6. L17.** "We found no study of what parallel decoding does to the words of a second language, or of what part of a language gap belongs to the decoder and what part to the model."
> We found no study of what parallel decoding does to words in a language other than English, and none that separates how much of a dLLM's Spanish–English accuracy gap comes from the planner and how much from the model's weights.

**S7. L19.** "…three models: \fdv, converted from the AR model \qwen, which we run as its control; Nemotron-Labs-Diffusion-3B (\nld), whose weights run in AR and diffusion mode; and \llada."
"Which" could refer to Fast-dLLM v2 or to Qwen2.5. "Whose weights run in AR mode" is opaque. "Control" for what is not said. LLaDA gets no description.
> We use three dLLMs, each chosen for the control it allows. Fast-dLLM v2 was converted from the AR model Qwen2.5-7B-Instruct, so running Qwen2.5 as well tells us how large the Spanish–English gap was before the conversion. NLD-3B is one set of weights that can decode one token at a time (AR mode) or by unmasking (diffusion mode), which lets us compare the two with the weights fixed. LLaDA-8B, trained as a dLLM from scratch with another tokenizer, checks that the main effect does not belong to one model.

**S8. L28.** "…lowers Spanish breaks by -4.92; a placebo boundary lowers them by -0.18."
"Lowers by −4.92" is a double negative. Without the baseline I cannot check the abstract's "about half". Without the placebo interval I cannot see that −0.18 means "nothing". The pace control (−1.34 [−2.41, −0.24]), whose interval excludes zero, is omitted, so the reader assumes the boundary explains everything.
> At two tokens per step, forbidding two pieces of one word in the same step lowers Spanish breaks from 8.83 to 3.91 per 100 words (−4.92, 95% CI [−5.97, −3.92]). Committing fewer tokens at random lowers them by 1.34 [−2.41, −0.24], and the same rule applied to shifted boundaries by 0.18 [−1.53, +1.18], an interval that contains zero.

**S9. L29.** "…a left-to-right frontier removes them while still committing 1.76 tokens per pass."
Figure 1, next to this text on page 2, says "L2R: one token per pass at the frontier". As a newcomer I read the two as a contradiction. The 1.76 belongs to PARD, which the intro never names, and it has no comparison point.
> PARD, a planner that commits the run of leftmost masked positions the model is confident about, removes them and still commits 1.76 tokens per pass on Spanish MGSM (Fast-dLLM v2's default threshold planner: 1.71).

**S10. L32.** "With the planner ruled out, \fdv has a Spanish--English accuracy gap +10.0 to +15.0 points wider than its source model, depending on the answer extractor."
"Ruled out" by what? "A gap +10.0 … wider" lacks a verb. The range has no interval. Its two ends have different status in the registry: `decomp.mgsm.gl2r` +15.0 is measured and part of the registered decomposition; `gap.fdl2r.extra` +10.0 is exploratory, CI [+1.5, +18.5], pending H5.
> Swapping the planner (L2R against PARD, a preregistered contrast) does not change Spanish accuracy measurably. Against Qwen2.5-7B, the model it was converted from, Fast-dLLM v2's Spanish–English MGSM gap is wider by 15.0 points with the standard answer extractor (preregistered; give its interval, or the registered +16.5 [+8.0, +24.5] under PARD) and by 10.0 [+1.5, +18.5] with ours (exploratory).

**S11. L33, first half.** "\nld matches its own AR mode in eleven languages but saves fewer forward passes outside English."
> With PARD, NLD-3B loses no MGSM accuracy against its own AR mode in any of ten languages (in Telugu both modes score near zero). The share of forward passes it saves, however, shrinks from 58% in English to 30% in Bengali.

(58% and 30% are 1 − 0.42 and 1 − 0.70, the pass ratios of Sec. 7; please check them against the registry.)

**S12. L33, second half.** "…a low-rank fine-tune on 6.1 million Spanish tokens raises its tokens per pass from 2.27 to 3.08 at the same accuracy."
A newcomer assumes the 6.1 million tokens are a Spanish corpus and the gain is Spanish-specific. Neither is true. The text is the model's own AR output, and English rises as much (2.40 to 3.13, Table 6). "At the same accuracy" reads as equality; the interval is [−4.0, +4.5].
> A LoRA fine-tune on 6.1 million tokens of Spanish text the model wrote itself raises its tokens per pass on Spanish MGSM from 2.27 to 3.08 (+0.81 [+0.74, +0.88]), with no measurable change in accuracy (+0.5 points [−4.0, +4.5]). English, which the fine-tune never saw, rises as much (2.40 to 3.13).

**S13. L4.** "Large language models write one token per forward pass…"
dLLMs are large language models too, and the sentence is the natural place to define AR.
> Autoregressive (AR) language models write one token per forward pass, so the time to answer grows with the length of the answer.

**S14. L8-9.** "That independence is harmless when the tokens belong to different words, and risky when they are pieces of the same word. Languages differ in how often this happens."
"Harmless" overstates and contradicts Section 2. "This" has no clear antecedent.
> We expect that independence to do the most damage inside a word, whose pieces constrain each other more tightly than neighbouring words do. How often two committed tokens fall inside one word depends on how many words the tokenizer splits, and that differs by language.

---

## 4. Steps missing from the argument

1. **The mechanics of a step** (§1, facts a to e). Proposed opening of P2, before the Sahoo sentence:
   > A dLLM starts from a block of mask tokens. At each step one forward pass predicts a token for every masked position, and a rule we call the planner commits some of those predictions; in the models we study a committed token keeps its position and is never revised. Tokens committed in the same step are predicted without seeing each other (Sahoo et al., 2024).
2. **Why order matters.** Finding 2 (L29) suddenly says the remaining breaks "come from committing pieces out of order", and nothing on page 1 prepares the reader for that. Section 5 says this mechanism was not preregistered, so it should not be moved into P2 as a prior expectation. One clause in finding 2 is enough, worded as the post-hoc hypothesis it is:
   > The breaks that remain fit a second mechanism, which we had not registered: a planner that ranks positions by confidence can commit the end of a word, or the word after it, before the word's first piece.
   This is also what Figure 1's top row shows (§6), so the figure can carry the explanation.
3. **Why separate planner from model, and why an AR control.** L17 introduces this second question with no motivation, and L19 says "which we run as its control" without saying what is being controlled. One sentence in P3:
   > A dLLM can also be worse in Spanish for reasons no planner can fix, for instance if the training that made it a dLLM saw little Spanish; separating the two needs an AR model with the same origin or the same weights.
4. **Why anyone would expect repairing words to repair accuracy.** L30 states a negative result with no setup. The Conclusion supplies the point ("Report word form next to task accuracy, because one can be repaired without the other"), and it belongs here, as the reading of the result.
5. **That k = 4 is a probe.** Finding 1 is the paper's headline, yet the intro never says that at k = 4 Spanish MGSM accuracy is 12.0 (Sec. 4), or that under Fast-dLLM v2's default threshold planner the Spanish excess is much smaller (2.53 against 0.15 per 100 words) and Spanish pays in forward passes instead (1.27 against 0.81 per word on MGSM). A newcomer leaves page 1 believing Fast-dLLM v2 breaks about 10% of Spanish words in normal use. One sentence after finding 1 prevents this, and Limitation 7 already says it.
6. **A map of the planners.** The findings use two axes (how many tokens per step, and where), but Table 1, which lays them out, is first referenced in Section 2. Cite Table 1 from the intro, at the first planner name.

---

## 5. Result paragraphs: question, hypothesis, refutation, result with interval, reading

| Finding | Question stated | Hypothesis | What would refute it | Result with interval | Reading |
|---|---|---|---|---|---|
| F1 (L25-26) | Implicit, through the hypothesis at L11 | Yes (L11) | **Missing**: the registered margin (an interval within 1 break per 100 words of zero) | Yes | Heading states it. The probe caveat is missing (§4.5). |
| F2, boundary (L28) | Implicit ("the cause") | Implicit | **Missing**: placebo and pace control as falsifiers | **No intervals**; baseline missing; pace control omitted | "The cause is" is stronger than Sec. 5, which concludes "as a hypothesis that these contrasts support and did not preregister". |
| F2, order and frontier (L29) | No | No (order never introduced) | No | 1.76 with no comparison point | "come from committing pieces out of order" is stated as fact; the body calls it a hypothesis. |
| F2, accuracy (L30) | No | No | n/a | **No interval** | "Does not repair" overreads [−2.5, +11.5], and its placement suggests the frontier planner does not help accuracy (S4). |
| F3, conversion (L32) | "What remains" | Implied | No | **No interval**; registered and exploratory numbers mixed | "What remains is in the model" is the strongest sentence on the page. The body says the NLD-3B contrast "suggests … and does not prove". |
| F3, eleven languages (L33) | No | No | No | No | "Eleven" against ten informative languages in Fig. 4. |
| F3, fine-tune (L33) | No ("remedy" in the title) | No | No | **No interval** | "At the same accuracy" should be "no measurable change". The English gain is omitted, so the reader assumes a Spanish-specific remedy. |

Required pattern for each numbered finding: one sentence for the question, the number with its interval, and a status tag (preregistered or exploratory). L20 says "We fixed the main contrasts … before the runs", but the reader cannot tell which findings those are. As far as I can tell from Sec. 3 (PDF 298-304) and the registry, they are finding 1 and the L2R-against-PARD contrast and decomposition of finding 3.

---

## 6. Figure 1

**Can I read it without the text?**
- **No masked positions are shown.** The figure shows two finished strings with pass labels, not a step, so it cannot teach what a step is. The paper outline planned it as step by step ("paso a paso"), and the drawn figure is not.
- **Only the word's pieces carry pass labels; the context tokens do not**, so I assumed the context was written first or did not matter. The stored trace (`generated/fig1_example.json`; run `nemo-a-flores-nemotron-labs-diffusion-3b-k4-b32-s0`, item `flores-es-0265`) says otherwise. Top-k committed " sea" (position 103) and " con" (106) at pass 16, then " sanc" (104) and "ada" (105) at pass 17. When pass 17 ran, only two masked positions were left between "sea" and "con", for a word that L2R writes with three tokens (" sanc", "ion", "ada"). The caption's "never writes the piece between them" suggests a slot was skipped, but no slot existed. The example shows both mechanisms of finding 2: the next word was committed before the word (order), and the two remaining pieces were committed in one pass. That makes it a better illustration than the caption claims, but the caption as written gives an incomplete account. "ada" was committed at confidence 0.36, which also shows what a fixed k forces.
- **The crop misleads.** The window starts at "un menor sea", so to a Spanish reader the correct row "un menor sea sancionada" looks like a gender-agreement error. The full output is "que su venta a un menor sea sancionada con una multa" ("that its sale to a minor be punished with a fine"), where "sancionada" agrees with "venta". The window also ends at "mult", which looks like a broken word in both rows. In the bottom row the next token is "a" ("multa"). In the top row it is " de", so the Top-k output really reads "con una mult de $1000", a second broken word. If I read Sec. 3 right, the metric would not count it, because " mult" is a single token (for the evidence checker).
- **Undefined labels.** The panel titles use "Top-k", "L2R", "frontier" and "any position". On page 1 none of these is defined, and the caption defines only L2R.
- **Model mismatch.** The figure uses NLD-3B, while finding 1 and the abstract's numbers are Fast-dLLM v2. Say why, or draw the example from Fast-dLLM v2.
- **Selection.** `analysis/fig1_example.py` picks the example with a fixed ranking rule (dropped or doubled piece first, longest matching left context). The caption should say that it was chosen by a rule and is illustrative, not a typical case.

**Spanish against English in grayscale.** Only Spanish appears, so the question does not arise. The highlighted pieces have a pale blue fill and a heavier border. In grayscale the fill nearly disappears but the border survives. A darker fill or hatching for "same pass" would make it robust.

**Size and placement.** On `page-02.png` the token text renders at footnote size and the "pass" labels smaller still, and roughly 40% of the figure's height is empty space between the two panels. Enlarge the text and close the gap. The figure is cited on page 1 (PDF 050) but floats to page 2, so a reader of page 1 never sees it. Defining the float at the very start of the intro source usually lets LaTeX put it at the top of page 1's right column.

**Does the caption state the reading?** No. It describes the two rows but never says what to conclude.

**Proposed redesign** (one column, two rows per planner, with the state before and after the pass):

```
Top-k, k = 4  (the 4 most confident masked positions, anywhere in the block)
  before pass t   ... su venta a un menor sea [M]  [M]  con  una mult de ...
  pass t          ... su venta a un menor sea sanc ada  con  una mult de ...   -> "sancada"
                                              t    t    t-1
L2R  (only the leftmost masked position)
  before pass t   ... su venta a un menor sea [M]  [M]  [M]  [M]  [M]  ...
  passes t..t+2   ... su venta a un menor sea sanc ion  ada  [M]  [M]  ...    -> "sancionada"
                                              t    t+1  t+2
```

(Top-k: t = 17; "con" was committed at 16 and every other context token earlier. L2R: t = 40. All values are from the stored traces.)

**Proposed caption:**
> Figure 1: How a word breaks. One Spanish word of a FLORES+ translation ("…que su venta a un menor sea sancionada con una multa…", *that its sale to a minor be punished with a fine*), decoded by NLD-3B with two planners; stored traces of the same item. Each box is a token position; [M] is still masked; numbers give the forward pass that committed the piece. Top, Top-k with k = 4 (the four most confident masked positions per pass): one pass earlier it had already committed "con" to the right, leaving two positions for a word that needs three tokens; it fills both in the same pass, "ada" at confidence 0.36, and outputs the non-word "sancada". Bottom, L2R (one token per pass, at the leftmost masked position): each piece is written after the one before it while the positions to its right are still masked, so the word gets the three tokens it needs. Example chosen by a fixed search rule (Appendix X); it illustrates the mechanism, not a typical rate.

---

## 7. AI-sounding prose

Most of the prose is plain, with short declarative sentences and almost no filler. The tells are in the headlines and the paired contrasts:
- **Abstract L6-7**, a triad of removals: "removes about half … removes none … removes the rest". The rhythm is constructed, and it hides that the three removals come from different planners measured against different baselines. Replace with S4.
- **Bold slogans** at L27 and L31: "The cause is the word boundary and the order, and decoding at the frontier removes both." "What remains is in the model." Replace them with descriptive headings:
  - "Committing two pieces of a word together explains about half of the Spanish breaks; left-to-right planners remove the rest."
  - "The remaining accuracy gap appears with the conversion to diffusion, not with the planner."
- **Chiasmus**: "Repairing word form does not repair task accuracy" (L30) and "does not restore task accuracy" (abstract).
- **Formulaic contrast**: "harmless when …, and risky when …" (L8).
- **Colon reveal**: "The remaining Spanish gap lies in the model:" (abstract L8).
- A mild metaphor: "attack this cost" (L5). Use "reduce this cost".

---

## 8. Proposed abstract (about 200 words)

> Diffusion language models (dLLMs) generate text by filling masked positions, several per forward pass; their decoding rules have been studied mostly in English. Tokens filled in the same pass are predicted without seeing each other, which we expect to harm most inside a word, and with our main model's tokenizer 33.4% of Spanish words take more than one token, against 5.9% of English words. We compare the same items in both languages on math, translation and instruction following, with three dLLMs, one autoregressive control and preregistered main contrasts. When a planner that fills the most confident positions goes from one to four tokens per pass, word breaks rise by 8.2 per 100 words in Spanish and 0.5 in English (difference +7.75, 95% CI [+6.50, +9.04]). Forbidding two pieces of one word in the same pass removes about half of the Spanish breaks, a placebo rule none; filling strictly left to right, several tokens at a time when confident, removes the rest. The remaining Spanish–English accuracy gap is not the planner's: converting an autoregressive model into a dLLM widened it, while a model trained for both modes keeps its autoregressive accuracy in ten languages. Our word-break detector and answer extractors await human validation. We release code and per-item results.

Notes: (i) I dropped the fine-tune to stay near 200 words. If it stays, say that English gains as much. (ii) The validation sentence now names the answer extractors too, because the conversion result depends on them (Sec. 6, Limitation 2).

---

## 9. Minor

- "Three models" (abstract L4, L19) against "the four models" (Sec. 3, PDF 209). Say "three dLLMs and one AR control".
- "Eleven languages" (abstract L8, L33) against Figure 4's "ten languages" (Telugu dropped because both modes score near zero).
- L10 points to "Section 3" for the fertility numbers; the reader looks for a table. Point to Table 2.
- L29: say that 1.76 is Spanish MGSM.
- Title, "Causes and Remedies": the fine-tune raises tokens per pass in English as much as in Spanish (3.13 against 3.08 after tuning), so it is a remedy for slow diffusion decoding, not for the Spanish gap. Frame it that way in finding 3 so the title does not overpromise.
- L36, release statement: make sure the link is anonymized for ARR.
