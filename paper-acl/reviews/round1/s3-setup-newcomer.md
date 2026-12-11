# Section 3 (Experimental Setup): Newcomer review, round 1

Reviewer role: Newcomer (NLP researcher, no prior work on diffusion LMs). Material read:
`reviews/material/03-setup.txt`, `page-03.png`, `page-04.png`, and for context sections 0-2, 4-7, the
appendix, `fig1-example.png`. Code and result files were opened only to check whether a rewrite I propose is true.

**Summary (five lines)**
1. The section is short and plain, but it is written for someone who already knows the design. It lists the parts (models, planners, benchmarks, metrics) and never says which model ran which decoder on which benchmark, so "what is compared with what" has to be pieced together from Sections 4-7 and the appendix.
2. From the word-break definition I could not label ten words by hand. It leaves out the frequency threshold, what happens to repeated words and to words cut by the length cap, and it writes the splice/non-word subtypes as if they were one more condition.
3. The two cost measures are defined but not motivated. They count different sets of forward passes without saying so, and the text never links them to wall-clock time, although the paper's own pilot (Appendix D) shows that fewer passes did not mean a faster answer at batch 16.
4. The section never says what "registered" means (where, when, what was fixed). It also leaves out that, by the registration's own rule, the main registered contrast is exploratory (Appendix A, deviation 2), so Section 4's "The hypothesis survives its test" reads as confirmatory.
5. Several terms appear without a definition (sub-block, cell, margin, smoke run, pair vs item). A cross-reference points at text that does not exist: Section 5 sends the reader to Section 3 for the two-machine caveat, and Section 3 does not mention it. Table 2 has no column saying what each model is used for, and its caption gives no reading.

---

## 1. Answers to the six questions of the brief

### 1.1 What each model is and why it is in the study (without the appendix)

| Model | What I understood from §3 | Why it is in the study, as §3 states it | What is missing |
|---|---|---|---|
| Fast-dLLM v2 7B | Qwen2.5-7B-Instruct, converted to block diffusion with ~1.31B tokens and "a diffusion objective alone" | Not stated. I inferred it is the main model because it comes first and most later tables use it | Say it is the main model and why: it has an AR source with the same tokenizer, and its published parallel decoder is Threshold. "Alone" only makes sense as a contrast with NLD's joint objective, two sentences later. "Its paper reports no language other than English" is ambiguous: no other language in the evaluation, or in the training data? Section 6 needs the second reading |
| Qwen2.5-7B-Instruct | The AR source of Fast-dLLM v2: same tokenizer, same starting weights | "as its AR control" | Control for *what*? One clause would do: "a Spanish-English difference that Qwen does not show was introduced by the conversion or by diffusion decoding". Without it, the reader learns the purpose only in Section 6 |
| NLD-3B | Starts from an unnamed AR model and is trained with a joint AR+diffusion loss, so one set of weights decodes both ways | Implicit only | Name the AR model (the citation is "Ministral 3"). State the reason: it lets the paper compare AR and diffusion decoding *with the weights fixed* (Sections 6 and 7), and it is a second training recipe for the Section 6 contrast. The 3B size against 7B/8B is not discussed here; Section 6 raises it later as a confound |
| LLaDA-8B-Instruct | A dLLM trained from scratch, with another tokenizer | "to check that the effect of Section 4 does not belong to one model" | "The effect of Section 4" points forward to a result the reader has not seen yet. Name the effect. §3 also does not say that LLaDA ran on a quarter of the MGSM and FLORES+ pairs only; I learned that in Section 4 |

The section says "four models", while the abstract and the introduction say "three models". Both counts can be right (three dLLMs plus one AR control), but a newcomer notices the mismatch. Suggested opening: "We use three dLLMs and one AR model (Table 2)."

### 1.2 What is compared with what

Not answered in §3. From §3 alone I know the axes (language, planner, model) but not the cells. From the later sections I had to assemble this:

- Spanish vs English on the same pair, same model, same decoder. This is the main axis, and it is always paired.
- Top-k k = 1 vs k = 4 (and k = 2), crossed with language: a difference in differences (Section 4; Fast-dLLM v2 on 3 benchmarks, LLaDA on 2, NLD-3B k = 2 vs 4 on 2).
- Four grouping rules vs plain Top-k at k = 2, Fast-dLLM v2, MGSM and IFEval only (Section 5).
- Confidence order vs frontier, crossed with fixed vs adaptive count, Fast-dLLM v2 (Section 5).
- A dLLM vs its AR reference: Fast-dLLM v2 vs Qwen, and NLD-3B diffusion vs NLD-3B AR (Section 6); NLD-3B in 11 MGSM languages (Section 7).
- Adapters M1 and M2 vs M0 on NLD-3B (Section 7).

§3 never mentions the nine other MGSM languages, the grouping-rule runs or the fine-tune. It also does not give the sign convention: Table 4 uses "en − es" for accuracy and "es − en" for word breaks, and Table 5 uses "Gap (en − es)". A newcomer needs these before Section 4. The fix is a "Decoders run" column in Table 2 (draft in §6 below) plus one sentence on signs: "Gaps are English minus Spanish for task scores and Spanish minus English for word breaks, so a positive gap is always bad for Spanish."

### 1.3 Word break: could I label ten words by hand?

No. Here is the exercise, with words built from the paper's own examples. "§3 label" is what I could decide from the Setup text alone.

| Word (Spanish output) | §3 label | What stopped me |
|---|---|---|
| `sancada` (Fig. 1, "sanc"+"ada") | break, but splice or non-word? | "a splice of pieces of two words": "sanc" is the start of *sancionada* and "ada" the end of many words, so I called it a splice. Figure 1 calls it a non-word. The code (`find_splice`, `broken_words_v2.py:596-614`) looks for the two donor words in the same output and treats a word whose two ends come from one output word as a non-word. Neither text says this. The subtype does not change the count, so §3 should not make the reader decide it |
| `Australianways` | break (splice) | fine |
| `gobierno` | ? | I cannot know whether it has ≥2 tokens without the tokenizer. Say that the check uses the model's own tokenizer |
| `nesecitamos` (a misspelling) | break | Absent from the dictionary, but is it "absent from a frequency list"? Every string has some frequency. The threshold (Zipf ≥ 1.5 in wordfreq) is only in Appendix B |
| `ONU` | skipped (acronym) | fine |
| `Juan` in mid-sentence | skipped? | "capitalized names": the rule is really "capitalized words that do not start a sentence" (Appendix B), so a capitalized non-name is also skipped and a name at the start of a sentence is checked |
| `bien-estar` | two words? | Inferable from "maximal run of letters". Appendix B makes it explicit; half a clause in §3 would help |
| `5km` | ? | "numbers are skipped", but is a letter run next to a digit skipped? Appendix B: yes |
| `sancada sancada` (repeated) | ? | "Repeated words are counted apart": counted twice, or kept out of the rate? The code (`table37.py:7-9`) gives precedence to duplicate, so the second copy is never a break. I could not tell that from the text |
| last word cut by the length cap | ? | Not mentioned. The factsheet (§7d) lists `cut_by_length` among the excluded words |

Problems with the definition sentence (§3, l. 64):
1. "and is either a non-word or a splice of pieces of two words" exhausts the cases: every unknown multi-token word is one or the other. It reads like a fourth condition. Move the subtypes to Appendix B, or present them as labels.
2. The frequency condition has no threshold.
3. It does not say that only multi-token words are checked *because* only they can be split by committing pieces together, and that one-token errors are therefore invisible by construction.
4. It does not say that the metric counts *every* malformed multi-token word, whatever its cause. The k = 1 Spanish rate of 2.36 per 100 words (Section 4) surprised me until I understood this. The cause is assigned by the contrasts, not by the metric.
5. "Cell" ("summed over the items of a cell") is not defined anywhere.
6. "We drop 28 IFEval pairs": dropped from what? From the word-break rates only (the appendix caption and Table 3's 463 pairs show this). Why? Because correct words of the requested third language would count as breaks. Say both.

Rewrite in §8 below.

### 1.4 Tokens per forward pass and forward passes per word

- **What they measure.** The definitions can be followed, but the *reason for having both* is missing. The only hint is "which is the cost a reader of that language pays". That phrase is a slogan (a reader pays no forward passes) and does not explain anything. Needed: tokens per pass measures how parallel a decoder is and ignores that a Spanish word needs more tokens. Passes per word measures compute per unit of text and includes that difference. The repo has an example where the two disagree, which would make the point in one sentence: on IFEval, Fast-dLLM v2 with Threshold commits *more* tokens per pass in Spanish than in English (1.67 vs 1.57) and still needs *more* passes per word (1.07 vs 0.91) (`results/comparison-final/checkpoint-1/tables/table42.md`; the two tokens-per-pass values are not in the paper's registry yet).
- **Which passes are counted.** The paragraph does not say, and per the code the two measures use different sets of passes. Tokens per pass divides by "distinct forwards that revealed a content token". Passes per word uses "(decode + commit forwards) / output words, prefill excluded" (header of `table42.md`; factsheet C3, C4). The text should say: which passes count (prompt encoding? the pass that caches a finished block?), that passes are counted per sequence even when 16 sequences share a batched forward, and that both measures are ratios of sums over the items of a cell.
- **Which words.** "The words of the output": the letter runs of the word-break metric? On MGSM, tokens for digits and punctuation cost passes but add no words, which matters for comparing benchmarks.
- **AR.** Say that tokens per pass is 1 by construction for AR and for L2R (Table 4 prints 1.00, which a newcomer may take for a measurement).
- **Time.** Neither measure is wall-clock time, and §3 should say so. Appendix D shows that at batch 16 Fast-dLLM v2 with Threshold runs at 1.00× the speed of Qwen in English and 0.69× in Spanish. A reader who sees "forward passes saved" in Section 7 will otherwise assume a speedup.
- **A third measure** appears later without definition: "forward passes per answer" (Section 7, Table 6, Table 8). Define it here too, or say it is the per-item mean of passes.

### 1.5 What the intervals cover

Partly answered: they cover the sampling of items and not run-to-run variation. Missing:
- They do not cover detector error. This follows from the bold sentence, but say it in the Statistics paragraph.
- "One seed" means little for greedy decoding. Per the factsheet (§2), the seed affects only the random-paced control. The run-to-run variation that actually exists is numerical: outputs depend on the batch size (Appendix D: 4 of 48 Spanish and 14 of 48 English outputs identical between batch 1 and 16) and possibly on the machine. A newcomer assumes greedy decoding is deterministic, and the paper contradicts that, so §3 must say it.
- No interval is corrected for multiple comparisons (Appendix A, deviation 3; Section 7 relies on this point).
- "Pooled contrasts resample within each benchmark" means a stratified bootstrap. Say so, and state the weights. The pooled Spanish rate at k = 1 (2.36) sits between FLORES+ (2.00) and IFEval (2.74), far from MGSM (0.67), so I infer the pooled rate is a ratio of sums dominated by the long IFEval and numerous FLORES+ outputs. The text should state it rather than leave it to inference.
- For corpus chrF++, say that the metric is recomputed on each resample.
- "Paired": paired across languages, across decoders, or both? Both, I think. Say it.

### 1.6 What "registered" means here

Not explained, and this is the most consequential gap of the section.
- *Where and how verifiable.* "Registered", with a citation to van Miltenburg et al., suggests a public, time-stamped registry (OSF, AsPredicted). If it is a dated file in the authors' repository, say so and say how a reviewer can check the date (commit hash in the released code).
- *What was fixed.* §3 lists the contrast of Section 4 and its margin, and the L2R/PARD contrasts of Section 6. Appendix A lists four registrations (it adds NLD-3B and the fine-tune) and says that only the FLORES+ contrasts of Section 6 were declared as tests. §3 and Appendix A should give the same list.
- *Order of events.* §3 says the pilot fixed "the metric and the analysis", and also that the contrast was registered "before the main runs". Appendix A says the metric was changed *after* registration, on the pilot. A newcomer cannot work out the order (register → pilot → change metric → main runs?) from §3.
- *The unmet precondition.* Appendix A, deviation 2: "The registration made the decision label conditional on a human validation ... by our own rule the label of the main contrast is exploratory." §3 instead says "We mark as exploratory every analysis that we did not register", which implies that registered means confirmatory. Section 4 then writes "The hypothesis survives its test". From §3 the reader concludes the main result is confirmatory, which contradicts the appendix. §3 is where this has to be said.
- *Vocabulary.* §3 says "registered" and Section 4 says "preregistered". §3 says "margin", Section 6 "relevance threshold", and Appendix A uses both. Pick one word for each concept and define it in §3. "Margin" is used in §3 before Section 4 defines it.

---

## 2. Terms used before they are defined (or never defined)

| Term | Where | Status | Fix |
|---|---|---|---|
| sub-block | Decoding, l. 40 | never defined; Background defines blocks only | "inside a block it fills four sub-blocks of 8 tokens in order" |
| cell | Word breaks, l. 65; also Section 4 ("its k = 1 cell") | never defined | "a cell is one model × decoder × benchmark × language" |
| margin | Statistics, l. 78 | defined only in Section 4 | define here, with its value (1 break per 100 words) and its role (refutation bound) |
| registered | Statistics, l. 78 | undefined | see §1.6 |
| smoke run | Task scores, l. 58 | lab jargon | "a pilot run" |
| the evaluation harness | Task scores, l. 57 | unnamed | "the LM Evaluation Harness" |
| pair vs item | Benchmarks, l. 48-51 | "the language of an item is its output language" (item = one version) vs "Every item has a Spanish and an English version" (item = the pair) | define both once |
| frequency list | Word breaks, l. 64 | unnamed, no threshold | "wordfreq, Zipf below 1.5" |
| splice | Word breaks, l. 64 | informal | give the example "Australianways", or drop it from §3 |
| AR decoder / diffusion decoder | Models, l. 8 | "decoder" can be confused with the decoder-only architecture | "decodes one token at a time (AR mode) or in parallel (diffusion mode)" |
| greedy | Decoding, l. 39 | ambiguous for dLLMs (greedy over tokens, or over positions?) | "each committed token is the most probable one at its position" |
| the effect of Section 4 | Models, l. 10 | forward reference to an unseen result | name it |
| NLD-3B (in Table 2) | Table 2 | the abbreviation is defined only in the introduction | spell it out in the caption or the row |
| forward passes per answer | Section 7, Tables 6 and 8 | not defined in §3 | add to Cost |

---

## 3. Sentences I had to read twice, with rewrites

1. *"Fast-dLLM v2 7B is Qwen2.5-7B-Instruct converted to block diffusion with about 1.31 billion tokens of instruction data and a diffusion objective alone"* →
   "Fast-dLLM v2 7B is Qwen2.5-7B-Instruct fine-tuned into a block diffusion model on about 1.31 billion tokens of instruction data, with the diffusion loss only (no next-token loss)."
2. *"its paper reports no language other than English."* →
   "Its paper evaluates only English and does not state the languages of the conversion data." (Pick whichever is true; Section 6 needs the second.)
3. *"we use it to check that the effect of Section 4 does not belong to one model."* →
   "we use it to check that the Spanish excess of word breaks under parallel decoding (Section 4) is not specific to one model."
4. *"MGSM asks grade-school math questions in the language of the answer"* →
   "MGSM poses grade-school math problems in each language, and the model answers in the language of the problem."
5. *"FLORES+ gives translation in both directions, English to Spanish and Spanish to English, and the language of an item is its output language."* →
   "In FLORES+ a pair is one sentence translated in both directions: its Spanish item translates the English sentence into Spanish, and its English item does the reverse."
6. *"we set its number of steps so that it commits one or four tokens per step on average."* →
   "we set its number of denoising steps to the length cap or a quarter of it, so that it commits on average one or four tokens per step, chosen by confidence as in Top-k." (Also: does LLaDA always fill the whole length cap, so that "tokens per step" includes the padding after the answer, unlike the tokens per pass of the Cost paragraph?)
7. *"The runs of Fast-dLLM v2, Qwen2.5-7B and LLaDA-8B keep the standard one of the evaluation harness"* → "use the default extractor of the LM Evaluation Harness". ("Keep" is not idiomatic here.)
8. *"The two disagree on some outputs and neither has been validated against human labels; each table says which one it uses, and Section 6 reports the comparison that depends on the choice under both."* →
   "The two extractors give different scores on the same outputs, by up to 10.5 points (Qwen2.5-7B, English MGSM: 79.0 vs 89.5), and neither has been checked against human labels. Each table names its extractor; Section 6, where the conclusion depends on the choice, reports both."
   (The 10.5 comes from Table 4, standard extractor, against Table 5, final-answer extractor, registry keys `score.mgsm.qwen.en` and `gap.qwen.en`. Please confirm both were scored on the same outputs; the registry note says Qwen was "rescored from runs/".)
9. *"The rate is word breaks per 100 words, summed over the items of a cell."* →
   "The rate of a cell is 100 × (breaks summed over its items) / (words summed over its items), so long outputs weigh more."
10. *"Repeated words are counted apart (Appendix B)."* →
   "A word identical to the word before it is counted as repetition, never as a break, and we report repetition separately (Appendix B)."
11. *"The annotation sheets are drawn and unlabelled"* → "We have sampled words for human annotation but have not labelled them".
12. *"Tokens per forward pass is the number of tokens before the end-of-text token divided by the forward passes that committed them."* → see the Cost rewrite in §8.
13. *"Forward passes per word divides the passes by the words of the output, which is the cost a reader of that language pays."* → see §8. Drop "the cost a reader of that language pays".
14. *"the Spanish and English versions of an item are drawn together, and pooled contrasts resample within each benchmark"* → see the Statistics rewrite in §8.
15. *"Before the main runs we registered the contrast of Section 4 and its margin, and before the runs of Section 6 the contrasts between L2R and PARD"*: the second half needs its verb back ("and, before the runs of Section 6, the contrasts ..."), and the whole sentence needs the content of §1.6.

---

## 4. Missing steps of the argument

1. **Design summary.** Nothing in §3 tells the reader which runs exist (§1.2). Every later section introduces its own subset. This is the main structural gap.
2. **Why batch size is mentioned.** "We run Fast-dLLM v2 and Qwen2.5-7B at batch size 16 ..." reads like an efficiency detail. The real reason is that greedy outputs change with batch size (Appendix D), so it is held fixed within a model. One clause fixes this.
3. **The two-machine caveat.** Section 5 says: "the two confidence cells ran on a different machine from the two frontier cells, and we have not measured token identity across machines (Section 3)". §3 says nothing about machines. Add one sentence to Decoding.
4. **Length caps.** Never stated, yet Section 7 relies on "55.0% of the PARD outputs reach the length cap" in Swahili. Per the factsheet (§2) the caps are 512 (MGSM), 128 (FLORES+) and 1,280 (IFEval); please confirm which config is final.
5. **Precision.** Not stated (bf16 on the L4, factsheet §1). It matters because the batch dependence is attributed to numerics (Appendix D does not isolate the cause).
6. **Forward passes vs time** (§1.4).
7. **What "cost" means for AR.** Tokens per pass is 1 and passes per word equals tokens per word. Say it, so that Tables 4 and 6 read without guessing.
8. **The registration's unmet precondition** (§1.6).
9. **Why Spanish and English only in §§4-6** while §7 has eleven languages. One sentence: the word-break detector needs dictionaries, and the fixed-k contrast in other languages is pending (H4). This is consistent with the brief's known state.

---

## 5. Result-bearing content in §3

§3 reports few results, but three statements carry numbers or measured claims.

| Content | Question | Hypothesis | What would refute | Result with interval | Reading |
|---|---|---|---|---|---|
| Table 2: share of multi-token words, FLORES+ references | implicit (how exposed are Spanish words?) | none needed (descriptive) | n/a | point values only; the registry says 35.csv has bootstrap CIs over sentences, which are not shown | **missing**. Proposed: "Under both measured tokenizers a Spanish word is 5.7 (Qwen) and 9.1 (LLaDA) times as likely as an English word to have more than one token" (arithmetic on the table: 33.4/5.9, 49.1/5.4) |
| Table 2 caption: NLD-3B Spanish questions need 1.16× the tokens of English ones | implicit | none | n/a | no n (the registry says 250 parallel MGSM questions), no interval | missing. It is also a different measure from the rest of the table, so it cannot be compared with 33.4/5.9 |
| "in a smoke run the standard one misread the LaTeX markup" | why a second extractor | n/a | n/a | no n, no rate | give "k of n outputs misread" |

---

## 6. Table 2 without the text

- **Can I read it alone?** Mostly. Model, training type and the two percentage columns are labelled, and the caption names the corpus and n. "NLD-3B" is not expanded. "same tokenizer" spanning both columns can be read as "no value". Repeat the numbers instead: "33.4 / 5.9 (same tokenizer)". "not measured" makes the reader ask why: the quantity needs only the tokenizer and no GPU (`scripts/fertility.py` "loads tokenizers only"), and the outline (`2026-12-09-paper-outline.md`, l. 64) already lists it as missing. Fill it, or say why it cannot be filled.
- **Units:** % in the header, fine. The caption then adds a ratio in another unit for one model. Move that sentence to the text, or report the same ratio for all three tokenizers.
- **Spanish vs English in grayscale:** not an issue. There is no colour, and the languages are separate labelled columns.
- **What to look at / reading:** the caption gives no reading (see §5).
- **What the table should also carry** (the outline planned a "decoders run" column, l. 64). Draft from the paper text only; please verify every cell:

| Model | Training | Multi-token words es / en (%) | Decoders run (Sections) |
|---|---|---|---|
| Fast-dLLM v2 7B | Qwen2.5-7B-Instruct converted to block diffusion | 33.4 / 5.9 | Top-k k = 1, 2, 4; Threshold; L2R; PARD (3 benchmarks); four grouping rules at k = 2 (MGSM, IFEval) (§4-6) |
| Qwen2.5-7B-Instruct | AR; source of Fast-dLLM v2 | 33.4 / 5.9 (same tokenizer) | AR (§5, §6) |
| Nemotron-Labs-Diffusion-3B (NLD-3B) | AR and diffusion, trained jointly | [fill] | AR; Top-k k = 2, 4; L2R; PARD; PARD after fine-tuning; 11 MGSM languages for AR vs PARD (§4, §6, §7) |
| LLaDA-8B-Instruct | diffusion from scratch | 49.1 / 5.4 | about 1 and 4 tokens per step, confidence order; ¼ of MGSM and FLORES+ pairs (§4) |

Proposed caption: "The models, how they were trained, the share of words (maximal runs of letters) that their tokenizer splits into two or more tokens in the FLORES+ reference translations (1,012 sentences per language), and the decoders we run with each. Under both measured tokenizers a Spanish word is 6 to 9 times as likely as an English word to have more than one token."

---

## 7. Prose

- **AI-sounding filler:** little. The section has no padding, formulaic "not X but Y" contrasts or hype. The one slogan is "which is the cost a reader of that language pays". Replace it with the explanation in §8.
- **The real problem is compression and non-idiomatic phrasing.** Several sentences pack two or three facts into a construction an English reader stumbles on: "does not belong to one model", "keep the standard one", "counted apart", "drawn and unlabelled", "in the language of the answer", "a diffusion objective alone", "the comparison that depends on the choice under both". Rewrites are in §3.
- **Bold sentence.** "**This metric has no human validation yet.**" is appropriate and honest. Keep it, and add the Qwen false-alarm anchor (Appendix B: 0.17 / 0.24 per 100 words), so the reader gets a rough sense of the noise floor right away.

---

## 8. Proposed rewrite (paragraph by paragraph)

My rewrite is longer than the current 0.9 page. To compensate: "with τ = 0.9" repeats Table 1; the provenance details of NLD-3B can shrink to one clause; "Forward passes are counted inside the decoding loop" merges into Cost; and a "Decoders run" column in Table 2 replaces the prose that each RQ section now spends on reintroducing its runs.

**Models.** We use three dLLMs and one AR model (Table 2). Our main model is *Fast-dLLM v2 7B* \citep{wu2025fastdllmv2}: Qwen2.5-7B-Instruct fine-tuned into a block diffusion model on about 1.31 billion tokens of instruction data, with the diffusion loss only. Its paper evaluates only English and does not state the languages of the conversion data. Because it keeps the tokenizer and starts from the weights of *Qwen2.5-7B-Instruct* \citep{qwen2025qwen25}, we run that model as an AR control: a Spanish–English difference that Qwen does not show was introduced by the conversion or by diffusion decoding. *Nemotron-Labs-Diffusion-3B* (NLD-3B; \citealp{fu2026nemotron}) continues the training of the AR model Ministral 3 \citep{liu2026ministral3} with the AR and diffusion losses together, so the same weights decode either one token at a time or in parallel. It lets us compare the two modes with the weights fixed. Its paper does not describe the languages of its training data. *LLaDA-8B-Instruct* \citep{nie2025llada} was trained as a dLLM from scratch with a different tokenizer. We use it to check that the Spanish excess of word breaks under parallel decoding (Section 4) is not specific to one model.

**Decoding.** Decoding is greedy: each committed token is the most probable one at its position. Fast-dLLM v2 writes the answer left to right in blocks of 32 tokens. Inside a block it fills four sub-blocks of 8 tokens in order, and at each forward pass the planner chooses which masked positions of the current sub-block to commit. NLD-3B uses blocks of 32 with no sub-blocks. The planners are those of Table 1. LLaDA-8B has no blocks: it denoises the whole answer, and we set its number of steps to the length cap or a quarter of it, so it commits on average one or four tokens per step, chosen by confidence. Answers are capped at 512 (MGSM), 128 (FLORES+) and 1,280 (IFEval) new tokens [confirm]. Greedy outputs still depend on the batch size (Appendix D), so we fix it within each model: 16 for Fast-dLLM v2 and Qwen2.5-7B, 32 for NLD-3B and 1 for LLaDA-8B. All runs use one NVIDIA L4 GPU in bfloat16 [confirm]. The confidence-ordered and frontier cells of Fast-dLLM v2 ran on two machines of the same type, and we have not checked that the machines produce identical tokens (Appendix A).

**Benchmarks.** Each benchmark has parallel Spanish and English versions. A *pair* is one problem, sentence or prompt in both languages, and an *item* is one of its two versions, labelled by the language of the expected output. MGSM \citep{shi2022mgsm} poses grade-school math problems in each language, and the model answers in the language of the problem; we prompt for step-by-step reasoning with no examples. It is our cleanest comparison across languages, because both versions of a problem have the same numeric answer. In FLORES+ \citep{nllb2022nllb,burchell2024oldi} a pair is one sentence translated both ways: the Spanish item translates English into Spanish, and the English item does the reverse. IFEval \citep{zhou2023ifeval} checks verifiable formatting instructions; its Spanish version is the professional translation IFEval\_es. We held out 50 pairs per benchmark as a pilot, used to fix the metric and the analysis, and report on the rest: 200 MGSM, 962 FLORES+ and 491 IFEval pairs. LLaDA-8B runs on a random quarter of the MGSM and FLORES+ pairs. NLD-3B also runs MGSM in nine more languages (Section 7). A *cell* is one model, decoder, benchmark and language.

**Task scores.** MGSM is scored by exact match of the extracted number, FLORES+ by corpus chrF++ \citep{popovic2017chrf,post2018sacrebleu}, and IFEval by prompt-level strict accuracy. For MGSM the extractor matters. The runs of Fast-dLLM v2, Qwen2.5-7B and LLaDA-8B use the default extractor of the LM Evaluation Harness \citep{biderman2026lessons}, which takes the last number of the output. For NLD-3B we wrote a final-answer extractor, because in a pilot run the default one misread the LaTeX (\verb|\boxed{}|) [confirm] with which this model ends its answers [k of n]. On the same outputs the two extractors differ by up to 10.5 points (Qwen2.5-7B, English: 79.0 vs 89.5), and neither has been checked against human labels. Each table names its extractor; Section 6, where the conclusion depends on the choice, reports both.

**Word breaks.** We count malformed words automatically. A word is a maximal run of letters, so a hyphen or an apostrophe splits it. We check only words that the model's tokenizer writes with two or more tokens, since only those can have two pieces committed in the same step. A checked word is a *word break* when no spelling dictionary of its language accepts it, it is rare in the wordfreq list (Zipf frequency below 1.5), and it is not a word of the other language. "sancada" in Figure 1 is one. We skip words next to digits, code or markup, all-capital acronyms and capitalized words inside a sentence (a proxy for names). A word identical to the one before it counts as repetition, not as a break, and we report repetition separately (Appendix B). The rate of a cell is 100 × breaks / words, both summed over its items. For IFEval, the word-break rates leave out the 28 pairs whose prompt asks for an answer in a third language, whose correct words would count as breaks. The detector counts every malformed multi-token word, whatever produced it; the contrasts of Sections 4 and 5 attribute breaks to the decoder. **This metric has no human validation yet.** We have sampled words for annotation but not labelled them, so every statement about word breaks is conditional on the detector. As a reference for its false alarms, the AR model Qwen2.5-7B, which never commits two pieces at once, has 0.17 breaks per 100 words in Spanish and 0.24 in English.

**Cost.** We count forward passes per sequence inside the decoding loop, not from a formula, and leave out the pass that encodes the prompt [confirm which passes count]. The two measures answer different questions. *Tokens per forward pass* measures how parallel a decoder is: the answer tokens (those before the end-of-text token) divided by the passes that committed at least one of them, summed over the items of a cell. It is 1 for AR decoding and for L2R by construction. It ignores that a Spanish word needs more tokens than an English one. *Forward passes per word* divides the decoding passes by the words of the output, so it measures compute per unit of text and includes that difference. The two can disagree: on IFEval, Fast-dLLM v2 with Threshold commits more tokens per pass in Spanish than in English (1.67 vs 1.57) yet needs more passes per word (1.07 vs 0.91). *Forward passes per answer* is the mean number of passes per item. None of these is wall-clock time: with batching, fewer passes need not mean a faster answer (Appendix D).

**Statistics.** Every interval is a 95% percentile interval from a bootstrap over pairs with 10,000 resamples. Each resample keeps a pair's Spanish and English items and its outputs under every decoder together, so differences between languages and between decoders are paired. Pooled contrasts resample within each benchmark, which keeps the benchmark mix fixed, and corpus chrF++ is recomputed on each resample. The intervals cover the choice of items only. They do not cover errors of the word-break detector, run-to-run differences (each cell ran once, and greedy outputs can change with batch size and machine), or multiple comparisons (no interval is corrected).

**Registration.** Before running the main items we fixed, in a dated file in our repository [say where; give the commit], the hypothesis of Section 4, its contrast and its *margin*, the smallest effect that would count as support (1 break per 100 words). Before the frontier runs we fixed the L2R vs PARD contrasts of Section 6, as tests on FLORES+ only, and we also fixed the comparisons for NLD-3B and the fine-tune listed in Appendix A. Three things changed afterwards. After the pilot we removed repetition from the metric. The registration made the decision on the Section 4 contrast conditional on a human validation of the metric that has not happened, so by our own rule we report that contrast as exploratory until the labels exist. We report intervals instead of the registered corrected p-values. Every analysis we did not register is marked exploratory where it appears.

---

## 9. Questions I would ask the authors

1. Where is the registration, is it public, and can a reviewer verify its date? Was the metric registered before or after the pilot?
2. Given deviation 2, why does Section 4 say "The hypothesis survives its test" rather than "the registered contrast is outside the margin; the decision waits for the validation"?
3. Why is Qwen2.5-7B scored with the default extractor when the final-answer extractor gives it 10.5 more points in English on what appear to be the same outputs? Does the default extractor misread Qwen too?
4. Which forward passes enter each cost measure, and are they counted per sequence or per batched forward?
5. Why is NLD-3B's multi-token share "not measured", when it needs only the tokenizer?
6. Does LLaDA fill the whole length cap, so that "one or four tokens per step" includes the padding after the answer?
7. Is a word cut by the length cap excluded from the denominator, skipped, or checked?

---

## 10. Required changes, most important first

1. **Registration (Statistics, l. 78-79):** define "registered" (where, when, what), give the order register → pilot → metric change → main runs, and state that by the registration's own rule the main contrast is exploratory until the metric is validated (Appendix A, deviation 2).
2. **Design summary (Table 2 / Models):** add a "Decoders run (Sections)" column, or one sentence per model, so that a reader knows which model ran which decoder on which benchmark, item subset and language. Also reconcile "four models" with the "three models" of the abstract and the introduction.
3. **Word-break definition (l. 63-67):** add the Zipf threshold, the repetition rule and the multi-token rationale, define "cell", say the IFEval exclusion applies to word-break rates only, and remove "is either a non-word or a splice" as a condition.
4. **Cost (l. 72-73):** say why both measures are needed (the IFEval disagreement makes the point), which passes each one counts, that both are ratios of sums per sequence, and that neither is wall-clock time (Appendix D). Replace "the cost a reader of that language pays".
5. **Intervals and decoding (l. 43, 77):** say that greedy outputs depend on batch size and that the two Fast-dLLM v2 machine groups were not checked for identity. Section 5 already sends the reader here for that caveat. Add that the intervals exclude detector error and are not corrected for multiplicity.
