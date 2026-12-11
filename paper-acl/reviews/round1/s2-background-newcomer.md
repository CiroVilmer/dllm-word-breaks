# Section 2 (Background and Related Work): Newcomer review, round 1

**Summary (five lines)**
1. The section is short, plain and mostly well cited. It defines step, planner and confidence well enough to repeat them, but I could not yet explain the frontier, PARD or the block/sub-block structure to a colleague without reading Sections 3 to 5.
2. The Planners paragraph is too compressed: Top-k and Threshold are named only in Table 1, Threshold has no rule for the case where no position passes, the frontier is "positions" (plural) with no prefix property, and L2R and PARD are not expanded.
3. Why two tokens committed in one step go wrong is stated only in the abstract ("independent predictions", "incompatible continuations"). A one-line example from the cited papers ("New City", "Danke Dank") and a pointer to Figure 1 would make it concrete at no space cost.
4. The Order paragraph uses "order effect", "parallelism effect" and "the same square" without defining them, and two quoted numbers (Xu's 25.63%, Fayyaz's r) lack the unit or scope a reader needs. Without them a reader can compare them wrongly with the paper's own numbers.
5. Main proposal: add a worked one-step example (eight positions with confidences) to Table 1, so that a single line defines confidence, frontier, Top-k, Threshold, L2R and PARD and shows why order matters. Pay for the space by cutting the English-only refrain that ends four paragraphs.

Line references: `txt L<n>` = line of `reviews/material/02-background.txt`; `PDF l.<n>` = line numbers printed on pages 2-3.

---

## 1. Could I explain the nine concepts after reading Section 2?

| Concept | Where defined | Could I explain it? | What is missing |
|---|---|---|---|
| Step | txt L6 (PDF l.110): "Each step is one forward pass" | Yes | Section 2 never says that a committed token is final (no remasking). The text uses four verbs for one act: "fills in" (L5), "revealed" (L6), "commits" (L6), "denoise" (L8). It also switches between "step" (Table 1, L42) and "pass" (Fig. 1, abstract). |
| Block | txt L8 (PDF l.116-119) | Partly | "denoise inside each block" is not explained for a masked model (it means filling the masked positions). Block size is not given here. The **sub-block**, where the Fast-dLLM v2 planners actually choose (Section 3, L40; Section 4, L6), never appears in Section 2, and L17 says "anywhere in the current block". |
| Planner | txt L13 (PDF l.126-128) | Yes | Fine. Peng et al. also let a planner remask committed tokens (reading log, group2 row 25); say that this paper narrows the term. Elsewhere the paper calls the same thing a "decoder" (L6, L40, Table 1 caption, abstract). |
| Confidence | txt L15 (PDF l.130-131) | Yes, after a second read | It sits in an appositive inside a list inside a sentence (see §3, sentence a). |
| Frontier | txt L17 (PDF l.136-137): "the leftmost masked positions" | Partly | The plural is ambiguous: how many positions count as "the frontier"? The key property is missing: a frontier planner always commits a run that starts at the leftmost masked position, so the revealed part of a block is always a prefix with no holes. |
| Top-k | Table 1 only; the text gives "a fixed number k per step" (L15) and "ranked by confidence" (L17) in two different sentences | Partly | The name "Top-k" never appears in the running text of Section 2. The clear definition is in Section 4, L6 ("the k most confident masked positions of the current sub-block"). Move it here. |
| Threshold | L15-16, name only in Table 1 | Partly | There is no rule for a step where no position passes τ. A newcomer asks whether decoding can stall. Fast-dLLM commits the most confident position in that case (Wu et al. 2025b, Sec. 3.3, per reading log group1 row 13), and the code does the same (methods factsheet §3b). PARD gets this fallback in L19 and Threshold does not, so the reader wonders whether the two differ here. |
| L2R | L18 (PDF l.137-138) | Partly | The abbreviation is never expanded in Section 2 (the Fig. 1 caption gives the idea). "the single leftmost masked token of each step" should read "one token per step, at the leftmost masked position". The missing step: L2R is the closest a dLLM gets to AR decoding while keeping the dLLM's weights. That is why it serves as the planner-free control of Section 6, and Section 2 should say so. |
| PARD | L19 (PDF l.139-142) | Partly | The acronym is not expanded. "the unbroken run of leftmost positions that pass τ" took two reads: does the run have to start at the frontier? (Yes: Hou and Kwok, Sec. 4, "scans the masked positions from left to right and unmasks consecutive positions until the first one that fails", reading log group1 row 16.) Say that PARD is L2R that may take several tokens when the model is sure. |
| Why two tokens in one step can fail | L7 (PDF l.114-116) and L38 (PDF l.143-145) | Only abstractly | "independent of each other given the current sequence" and "join pieces of incompatible continuations" are correct, but give a newcomer nothing to picture. The cited papers contain short examples (see §4). Section 2 never points to Figure 1, which shows the in-word failure. The second mechanism, committing the end of a word before its beginning (Section 5, L33), is not foreshadowed. |

**Bottom line.** I could tell a colleague that a dLLM writes several tokens per forward pass and that a planner picks which ones. I could not yet tell them what PARD does when the frontier position fails, whether Top-k chooses among 8 or 32 positions, or what concretely goes wrong when two tokens are committed together.

---

## 2. Terms used before they are defined (or never defined)

| Term | First use | Problem | Fix |
|---|---|---|---|
| frontier, planner, Top-k | Intro item 2 (L27-29), Fig. 1 caption, Intro item 3 (L32) | Used in the contribution list before Section 2 defines them | Gloss them in the intro ("the frontier, the leftmost position still masked") or refer forward to Table 1 |
| denoise | txt L8 | Not defined for masked models | "fill the masked positions of each block over several steps" |
| sub-block | not in Section 2 | Section 2 says "current block"; Sections 3-4 say sub-block | Use "sub-block" in L17 and refer to Section 3 |
| parallelism | txt L42, L50 | Never stated as "tokens committed per step" | Define once: "the number of tokens a step commits, its parallelism" |
| order effect, parallelism effect | txt L50 | Undefined | See §3, sentence i |
| square | txt L52 ("the same square") | First and only use in Section 2; the reader meets the square only in Section 5, L73 | "the same 2×2 design: Table 1 with k = 1" |
| word form | txt L52 | The outcome is called "word breaks" in Section 3 | "add word breaks (Section 3) as an outcome" |
| multimodality | txt L39 | An NLP reader may think of images and text | Add "(the target distribution has several modes)" |
| the sampler's own likelihood | txt L62 | "Sampler" is not defined anywhere | "fine-tuning a model on the likelihood of the sampler it will run" |
| matched accuracy | txt L59 | Unclear what is matched to what | See §3, sentence k |
| "the last three" | txt L62 | The reader must count citations to know which three | Name them: dParallel, d3LLM and Mix-FT |
| "the related effect" | txt L64 | Which effect? | "a related loss: ... forget how to generate in other languages" |
| L2R, PARD | txt L18-19 | Not expanded | "left to right (L2R)"; expand PARD or say "named PARD by its authors" |

**Vocabulary for the two factors.** One pair of choices appears under three sets of names:
- Section 2 text: "how many" and "where".
- Table 1: "Fixed/Adaptive" and "Any position, by confidence / Frontier only".
- Table 4 and Section 5: "parallelism" and "Order: Confidence/Frontier".

Pick one pair and use it in Table 1, Table 4 and the text. I suggest "count rule (fixed or threshold)" and "order (confidence or frontier)", because Section 5 and Makarov et al. already speak of order and parallelism.

---

## 3. Sentences I read twice, with rewrites

a. **L15 (PDF l.129-132)** "The first is how many tokens to commit: a fixed number k per step, or every position whose confidence, the probability of its most likely token, exceeds a threshold τ."
→ "The confidence of a masked position is the probability the model gives to its most likely token. The first choice is how many positions a step commits. \topk commits the $k$ most confident ones. \thr commits every position whose confidence exceeds $\tau$, and the most confident one if none does \citep{wu2025fastdllm}."

b. **L17 (PDF l.135-137)** "The second choice is where to commit: anywhere in the current block, ranked by confidence, or only at the frontier, the leftmost masked positions."
→ "The second choice is where. \topk and \thr may commit any masked position of the current sub-block (Section 3). Frontier planners commit only a run that starts at the \emph{frontier}, the leftmost masked position, so the revealed tokens always form a prefix."

c. **L18** "\ltr commits the single leftmost masked token of each step."
→ "Left to right (\ltr) commits one token per step, at the frontier: AR order with the dLLM's own weights."

d. **L19** "\pard applies the threshold to the frontier: it commits the unbroken run of leftmost positions that pass τ, and the leftmost one when none passes."
→ "\pard \citep{hou2026pard} scans right from the frontier and commits positions until the first whose confidence does not exceed $\tau$; if the frontier position fails, it commits that one alone. It is \ltr that may take several tokens when the model is sure."

e. **L7 (PDF l.114-116)** "The predictions of one step are independent of each other given the current sequence."
→ The introduction already says it more plainly (intro L7: "The tokens committed in the same pass are predicted without seeing each other"). Reuse that wording, or write: "Within a step the model predicts each masked position from the current sequence alone; the prediction at one position does not see what the step commits at another \citep{sahoo2024mdlm}."

f. **L38 (PDF l.143-145)** "Committing several tokens from independent predictions can join pieces of incompatible continuations."
→ See §4 for a version with an example.

g. **L45 (PDF l.162-166)** "...ask future work to separate the effects of tokenization and decoding order, which is the subject of Sections 4 and 5."
"which" could refer to the cross-lingual setting or to the separation of effects.
→ "...and ask future work to separate the effects of tokenization and of decoding order. Section 4 takes a second language; Section 5 separates the two effects."

h. **L48 (PDF l.167-170)** "A dLLM may commit tokens in any order, yet current models score best close to left to right."
→ "A dLLM can fill positions in any order, yet current models score best when decoded nearly left to right."

i. **L50 (PDF l.172-176)** "...cross order with parallelism in several models; for \fdv on GSM8K they report an order effect of +5.3 points and a parallelism effect of -1.9."
→ "\citet{makarov2026frontier} run each combination of order (confidence or frontier) and parallelism (one or several tokens per step) on several models. For \fdv on GSM8K, with a 128-token window, they report that frontier order adds 5.3 accuracy points (averaged over both levels of parallelism) and that several tokens per step cost 1.9 points (averaged over both orders)."
The definitions, the unit and the 128-token window are in reading log group1 row 17 (Makarov Table 2 caption). The window matters: L52 says "the same square", and this paper uses sub-blocks of 8. A reader who compares the two sets of numbers should know the windows differ.

j. **L56 (PDF l.183-188)** "For a dLLM the cost can compound: ... find that languages with more tokens per word also need more forward passes per token (r = +0.65 over 20 languages)."
→ "For a dLLM the cost can grow twice: more tokens per word, and fewer tokens committed per forward pass. \citet{fayyaz2026diffusion} translate 200 FLORES sentences into 25 languages with one dLLM (DiffusionGemma); over the 20 languages written with spaces between words they report $r = +0.65$ between tokens per word and forward passes per token."
Without the space-delimited qualifier, "20 of 25" looks like an unexplained exclusion (reading log group3 row 10). The paper's own unit is tokens per pass (Section 3, Cost), so state Fayyaz's direction in those terms, or say once that one unit is the reciprocal of the other.

k. **L59 (PDF l.191-193)** "We add an AR control with the same weights and compare languages at matched accuracy (Section 7)."
→ "We add an AR run of the same weights and compare, across eleven languages, how many forward passes diffusion decoding saves where it matches AR accuracy (Section 7)."

l. **L62 (PDF l.194-200)** "...the last three report English benchmarks only."
→ "...; dParallel, d3LLM and Mix-FT evaluate English only."
Mix-FT is judged by LLM raters on English text, not on benchmarks (reading log group3 row 15), so "benchmarks" is also slightly off.

m. **L64 (PDF l.204-205)** "\citet{vu2022forgetting} show the related effect for multilingual models tuned on English alone."
→ "\citet{vu2022forgetting} show a related loss: a multilingual model fine-tuned on English alone forgets how to generate other languages."

---

## 4. Missing steps of the argument

1. **No concrete picture of the failure.** The cited papers provide one, so adding it costs no evidence:
   - Kang et al. (Sec. 1, reading log group2 row 11): a model "might generate 'New City' instead of the correct 'New York' or 'Mexico City'".
   - Gu et al. (Sec. 2.3, reading log group1 row 23): "Danke schön." and "Vielen Dank." also license "Danke Dank."

   Proposed text for L38-39:
   "Committing several tokens from one forward pass can combine pieces of different continuations: where both "New York" and "Mexico City" fit, a model may write "New City" \citep{kang2026parallelbench}. \citet{gu2018nat} named this the multimodality problem in non-autoregressive translation (the target distribution has several modes), and \citet{ghazvininejad2019maskpredict} linked it to repeated tokens. Inside a word the same failure gives a non-word (Figure~\ref{fig:example})."

   Keep the Figure 1 pointer descriptive. The figure shows the outcome, not which continuation each piece came from, so do not claim a mechanism for that item.
2. **The prefix property of frontier planners is never stated.** It is the reason frontier planners cannot "commit the end of a word before its beginning" (Section 5, L33). Without it, the move from Section 4 to the frontier result in Section 5 looks like an empirical surprise instead of a designed contrast. One clause in the Planners paragraph solves it (§3, sentence b).
3. **Why L2R is the right control.** Section 6 relies on "\ltr and \pard share weights and order and differ only in parallelism", and on L2R being the closest a dLLM gets to its AR source. Section 2 should state this role once (§3, sentence c).
4. **Why the paper counts multi-token words and not fertility.** L55 defines fertility (Rust et al.), but the paper's measure is the share of words split into two or more tokens (Table 2, abstract). Rust et al. define that measure too, as "the proportion of words where the tokenized word is continued across at least two sub-tokens" (Sec. 4.2, reading log group3 row 9). Cite it and say why it fits here: only a word with two or more pieces can have two pieces committed in one step.
5. **The order mechanism for word form.** The Order paragraph discusses only accuracy. One sentence ("a confidence-ordered planner can commit the end of a word before its beginning; Section 5 tests whether this also breaks words", worded as a hypothesis) would prepare the second mechanism.

---

## 5. Paragraphs that report (literature) results

Section 2 reports no result of its own. For each quoted number I checked whether a reader can interpret it.

| Number | States the conditions? | Unit / interval | Problem for the reader | Fix |
|---|---|---|---|---|
| Xu and Cai: near zero → 25.63% (L42) | "on one benchmark" only | % of what? | The rate is a share of **outputs** with a malformed word (92/359 ASSET outputs, Dream-7B-Instruct, 128 steps; reading log group1 row 18). The paper's own rate is per 100 words, and its Spanish k = 4 rate is 10.57. A reader will set 25.63 next to 10.57 and conclude the wrong thing. | "...from 0.3% to 25.63% of outputs on ASSET with Dream-7B" |
| Makarov: +5.3 and -1.9 (L50) | Model and benchmark given | Unit missing (accuracy points); Makarov's intervals (±1.9, ±0.9, reading log) omitted; window size omitted | "order effect" and "parallelism effect" are undefined | §3, sentence i; add the ± they report |
| Fayyaz: 200 sentences, 25 languages, r = +0.65 over 20 (L56) | Model not named | p = 0.002 omitted (fine) | Why 20 of 25 is unexplained | §3, sentence j |

None of these reads as the paper's own result, and all are attributed. That part is handled well.

---

## 6. Table 1

- **Readable without the text?** Mostly.
  - The two headers name the two choices, and the caption explains "frontier" implicitly ("commit only the leftmost masked positions").
  - Three things are missing. τ is not defined in the table or caption ("confidence threshold"). "Adaptive" is a label the text never uses. "L2R (one)" reads oddly; "L2R (k = 1)" or "one token" says the same thing more clearly.
  - Each cell could carry its source (Threshold: Wu et al.; PARD: Hou and Kwok) so the table also serves as related work.
- **"The four planners of this paper" / "Two choices describe every planner in this paper" (L14)** is not accurate:
  - The four Section 5 variants (one-per-word, no-adjacent-pair, random-paced, shifted boundary) are planners too. They add a third choice: which positions may share a step.
  - LLaDA runs a scheduled count, not a fixed k (methods factsheet §3e).
  - Write: "Two choices describe the four planners we compare; Section 5 adds variants of \topk that limit which positions may share a step."
- **Grayscale:** no colour is used, so nothing to fix. No languages appear in this table.
- **Caption states the reading?** No. It restates the design but does not say what to look at. Add: "With k = 1 the four cells form the 2×2 design of Section 5 (Table 4)."
- **Column names** should match Table 4 ("Order: Confidence / Frontier"); see the vocabulary note in §2.

---

## 7. The definition I would want as a diagram or example

**A worked example of one step, inside Table 1.** It defines confidence, frontier, Top-k, Threshold, L2R and PARD in one line. It also shows the threshold fallback and the hole that confidence order leaves, which is the order mechanism of Section 5. Proposed layout (an illustration, not data):

> Example step: one sub-block of eight masked positions, position 1 is the frontier.
> Confidence: .95 .97 .60 .92 .99 .40 .30 .20

| Tokens per step | Confidence order (any position) | Frontier order (leftmost run) |
|---|---|---|
| Fixed | Top-k, k = 2: commits 2, 5 | L2R: commits 1 |
| Threshold τ = 0.9 | Threshold: commits 1, 2, 4, 5 | PARD: commits 1, 2 (stops at 3) |

Caption addition: "Confidence-ordered planners can leave position 3 masked between committed tokens; frontier planners cannot. Had position 1 scored .50, PARD and L2R would commit position 1 alone and Threshold would commit 2, 4, 5."

Cost: about four lines of table and two of caption. The cut proposed in §8 pays for it.

A second, smaller wish: mark the frontier (an arrow) and, if the trace allows, the sub-block boundary on Figure 1. The figure already shows a row of tokens, so this adds no space.

---

## 8. AI-sounding prose

The section is mostly plain and free of filler. One pattern reads as a template: four paragraphs end with "[prior work] ... limited to English" and then "we do it in Spanish":
- L44 "Both are limited to English."
- L51 "Every task they run produces English text or code."
- L62 "the last three report English benchmarks only."
- Section 3, L6 "its paper reports no language other than English."

Say it once, at the top of the section: "Unless noted, the work below evaluates English outputs only." Keep only the gap specific to each paragraph (Fayyaz: no AR run, quality not held fixed; Rivera: no variation in tokens per step). This also frees the space for §7.

Minor: "For a dLLM the cost can compound" (L56) reads like a slogan until its mechanism is given; the rewrite in §3, sentence j, states the mechanism first.

---

## 9. Proposed Planners paragraph (drop-in, about two lines longer than now)

> \paragraph{Planners.}
> We call \emph{planner} the rule that picks which masked positions a step commits \citep{peng2026pathplanning}; in this paper a committed token is never changed. The \emph{confidence} of a masked position is the probability the model gives to its most likely token. Our four planners differ in two choices (Table~\ref{tab:planners}). The first is how many positions a step commits: \topk commits the $k$ most confident; \thr commits every position whose confidence exceeds $\tau$, and the most confident one if none does \citep{wu2025fastdllm}, so it commits more when the model is sure. The second is the order: \topk and \thr may commit any masked position of the current sub-block (Section~\ref{sec:setup}), while frontier planners commit only a run that starts at the \emph{frontier}, the leftmost masked position, so the revealed tokens always form a prefix. Left to right (\ltr) commits the frontier alone, one token per step: AR order with the dLLM's weights. \pard \citep{hou2026pard} scans right from the frontier and commits positions until the first whose confidence does not exceed $\tau$, and the frontier alone if it fails; it is \ltr that may take several tokens when the model is sure.

The "never changed" clause is supported by the factsheet (§3e: `DecodeState.reveal` refuses non-masked positions). Peng et al.'s planner also covers remasking (reading log group2 row 25), so the narrowing is worth this clause.
