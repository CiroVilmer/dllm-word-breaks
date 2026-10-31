---
type: paper
status: draft
created: 2026-10-31
updated: 2026-10-31
author: ciro
written_by: claude-code
tags: [paper, summary, dlm, decoding-cost, forward-passes, adaptive-decoding, fertility, multilingual, spanish, h-001]
stage: 2
source: "Fayyaz et al. (2026): Diffusion Language Models Change Speed Across Tasks and Languages. arXiv:2610.25835v1. https://arxiv.org/abs/2610.25835"
arxiv_id: "2610.25835"
verified_against_pdf: false
related: ["[[H-001-co-reveal-broken-words]]", "[[2026-10-26-h001-smoke]]", "[[fertility]]", "[[nfe]]", "[[open-questions]]"]
---

# Fayyaz et al. (2026): diffusion language models change speed across tasks and languages

> **No human review yet.** An agent (Claude Code) wrote this summary from a full read of the PDF (16 pages, arXiv v1). A second agent reviewed it against the PDF (2026-10-31) and its fixes were applied; a human review is still pending. No conclusion here has been checked by a person. Cite the paper, not this summary, until a human has reviewed it.

Claim markers used in this note:

- `[sourced: Fayyaz et al. 2026, §x / Fig. y / Table z]`: stated by the paper in that place. Values read off a plot are marked "approximate reading".
- `[measured: link]`: our own measurement, with a link to the experiment note.
- `[hypothesis]`: our interpretation, not verified. Our own arithmetic on the paper's numbers is marked `[hypothesis: my calculation]`. Background that the paper does not state is marked `[background, not from the paper]`.

**Figures.** This paper is licensed CC BY-NC-SA 4.0 (see §1), which does not allow redistribution. The team decided to include figures anyway, because the repo is private and the summaries will not be published if it ever becomes public. Figures 1–7, D.1 and F.1 are cropped from the PDF into `figures/` (content unchanged), each marked with its source and license, and each is also described in words. Remove `figures/` and the embeds before any publication of this repo.

---

## 1. Record

| Field | Value |
|---|---|
| Title | Diffusion Language Models Change Speed Across Tasks and Languages |
| Authors | Mohsen Fayyaz (UCLA); Ali Modarressi (CIS, LMU Munich; Munich Center for Machine Learning); Daniel Israel (UCLA); Lucas Bandarkar (UCLA); Nanyun Peng (UCLA). `[sourced: Fayyaz et al. 2026, title page]` |
| Version read | arXiv **v1**, submitted 19 Oct 2026. The arXiv page says "Submitted on 19 Oct 2026", version v1, 367 KB. The PDF stamp reads `arXiv:2610.25835v1 [cs.CL] 19 Oct 2026`. `[sourced: arXiv abstract page, checked 2026-10-31; PDF p.1]` |
| Link | https://arxiv.org/abs/2610.25835. Local PDF: `literature/pdfs/2610.25835-dlm-speed-tasks-languages.pdf` (git-ignored). |
| License | **CC BY-NC-SA 4.0.** The arXiv "view license" link points to `creativecommons.org/licenses/by-nc-sa/4.0/`. Checked 2026-10-31 on the arXiv abstract page. |
| Consequence of the license | The brief allows figures under CC BY, CC BY-SA, CC0 "and similar". The NC term restricts commercial use, and the brief's list does not name it, so NC-SA is not covered by the default rule. The team has since decided to include figures for private study only (private repo; summaries not to be published), so Figures 1–7, D.1 and F.1 are embedded. Remove them if the repo or summaries are ever made public. |
| Venue | None visible on the first page of the PDF. `[sourced: PDF p.1]` |
| Paper type | Empirical measurement study with analysis. The paper does not propose a planner or a model. It has one small application: weighting votes by decoding speed (§6). |
| Models | **DiffusionGemma-26B-A4B-it** (`google/diffusiongemma-26B-A4B-it`): 25.8B parameters in total, about 3.8B used per token, mixture of experts; blocks of 256 tokens; up to 48 steps per block; "trained with uniform diffusion". **DreamReasoner-8B** (`Dream-org/DreamReasoner-8B`): 8.2B, dense; masked diffusion; blocks of 32 tokens; up to 32 steps per block. `[sourced: Table A.1; §2 "Models"]` |
| Hardware | NVIDIA H100 GPUs, one item at a time, for the task runs. The paper does not state hardware for the multilingual runs separately. `[sourced: App. C]` |
| Benchmarks | Seven task datasets in three groups (Table B.1, Fig. 1). Three rewriting tasks added from §3.1 on: WMT23 German-to-English, ACI-Bench clinical notes, BookSum chapter summaries. Math problems from MathArena (255 items). For §4.2, 160 competition-math problems from 5 contests with 5 seeds each. For §5, 200 FLORES-200 English sentences translated into 25 languages. For §6, the 255 math problems with 5 runs each. `[sourced: §2 "Tasks"; Table B.1; §4.2; §5; §6; App. D]` |

---

## 2. The question and why it matters for our project

**The paper's question.** A diffusion language model (dLLM) writes several tokens per forward pass, and it decides during generation how many passes to spend. So two outputs of the same length can cost very different numbers of passes. The paper asks which properties of an output make it cheap or expensive to decode, and whether this cost varies across tasks, across the reasoning trace versus the final answer, and across languages. `[sourced: Fayyaz et al. 2026, Abstract; §1]`

**The paper's short answer.** `[sourced: Fayyaz et al. 2026, Abstract; §§3–6; Conclusions §8]`

- **Task.** Text copied or lightly edited from the input is cheap. Open-ended writing is expensive. In DiffusionGemma, story generation needs 11.43 passes per 100 tokens and grammar correction 3.72, a ratio of about 3.1.
- **Two output properties** explain much of this gap: *novelty* (how much of the output is not copied from the input) and *surprisal* (how rare its words are within the task). A combined measure, "new information" (NI), tracks cost better than either alone.
- **Within a response.** With thinking on, the final answer is cheap when it repeats the model's own reasoning trace and costly when it adds something new.
- **Languages.** Languages that the tokenizer splits into more pieces per word also need more passes per token. The paper calls this a "double multilingual tax".
- **Correctness.** On the same math problem, wrong answers take more passes per token than correct ones. Weighting votes by decoding speed beats plain majority voting by 4.2 points with two answers and 2.3 points with five.

**Why it matters for us.**

1. **It is, as far as we know, the only paper in our literature folder with Spanish data on dLLM decoding cost** `[hypothesis: not checked against every paper; literature/README.md lists no other Spanish or fertility result]`. One row of Table D.1 covers Spanish: 36.4 tokens and 5.33 passes per sentence, 15.7 passes per 100 tokens, fertility 1.71, chrF++ 54.5 `[sourced: Table D.1]`. The paper covers only DiffusionGemma for languages.
2. **It is the closest antecedent we have to H-001 (tokenizer fertility times parallel decoding).** It measures fertility and per-token pass cost across languages. It does **not** measure word breakage, and it does not compare planners. Our H-001 is about co-revealing several sub-word pieces of one word in the same step. The paper does not test that directly.
3. **Its cost metric is the inverse of the "tokens per forward pass" that our smoke runs report.** Our smoke note reports tokens per step. §13 gives a bridge between the two `[hypothesis: my calculation]`.
4. **It separates the language effect from the tokenizer effect, partly.** For autoregressive (AR) models the cost is 100 by definition, so AR passes do not show any language effect. The paper's language effect for dLLMs is what our Spanish AR-versus-dLLM comparison has to account for (§13).

**Limits, in brief** (details in §12): the paper measures passes, not wall-clock time, and it reports no quality measure for Spanish beyond one chrF++ number. It is correlational. It uses two models, and only one of them was run on languages.

---

## 3. Concepts needed, explained from scratch

### 3.1 Forward pass, token, and the AR baseline

An autoregressive (AR) model runs the network once per generated token. Its cost is therefore always one forward pass per token. The paper uses this as its reference: "An autoregressive model always has a cost of 100." `[sourced: Fayyaz et al. 2026, §2 "Cost"]`

A diffusion model runs the network once per **denoising step**. In one step it can output several tokens. The paper's example: a model that writes 20 tokens per step has cost 5, meaning 5 passes per 100 tokens. `[sourced: §2 "Cost"]`

Worked example (illustrative, not from the paper): an AR model producing 10 tokens uses 10 passes. A diffusion model producing the same 10 tokens in 4 steps uses 4 passes, so its cost is 100 × 4/10 = 40 passes per 100 tokens. `[hypothesis: illustrative example]`

The pass that reads the prompt (the context) is **not counted**. The paper compares this to not counting prompt processing for an AR model. `[sourced: App. A]`

### 3.2 Block diffusion (semi-autoregressive decoding)

A masked diffusion LM starts with a sequence of masked positions. Over several steps it fills in some of them. The paper describes this as diffusion models "iteratively refin[ing] groups of tokens, often 'committing' a variable number of tokens at each step." `[sourced: §1]`

Both models here decode in **blocks**: the output is produced block by block, left to right, and inside a block many tokens are filled in parallel. The paper calls this semi-autoregressive block diffusion, citing Arriola et al. (2025). `[sourced: §2 "Models"]`

DiffusionGemma uses blocks of 256 tokens. DreamReasoner uses blocks of 32. `[sourced: Table A.1]`

### 3.3 Adaptive step count: the native decoders

The paper's central mechanism is that the model itself decides, step by step, how many tokens to commit. In the paper's words, both models "dynamically determine step counts by committing only tokens that meet a target confidence threshold. Adaptive step counts are the basis of decoding effort." `[sourced: §2 "Models"]`

Table A.1 gives the two decoders' rules (reproduced in §5):

- DiffusionGemma: "lowest entropy first, up to a total entropy of 0.1".
- DreamReasoner: "every token with confidence ≥ 0.9".

Explanation. Under a confidence rule, every masked position whose top prediction is confident enough (here ≥ 0.9) is committed in that step. Confident text, such as copied text or code boilerplate, therefore commits many tokens per step and needs few passes. Uncertain text commits few tokens per step and needs many passes. The paper does not give the exact DiffusionGemma algorithm beyond the table phrase, and it does not say what DreamReasoner does when no token reaches the threshold. `[sourced: Table A.1; §1; §2; the algorithmic gaps are our reading of what the paper omits]`

### 3.4 Cost (Eq. 1) and tokens per forward pass

For a diffusion output *y* with P forward passes and T tokens:

cost(y) = 100 × P / T (Eq. 1). `[sourced: §2 "Cost", Eq. 1]`

The paper calls this "the inverse of the tokens per forward pass (TPF) that diffusion decoding typically reports as its speed." So cost = 100 / TPF. `[sourced: §2]`

Worked example with the paper's own numbers: a DreamReasoner story has cost 95.47, so its TPF is 100 / 95.47 ≈ 1.05 tokens per pass `[hypothesis: my calculation]`. A DiffusionGemma story has cost 11.43, so its TPF is about 8.7. The paper's Table C.1 lists "tokens/pass" for each task as 8.7 for DiffusionGemma stories, which matches `[sourced: Table C.1; hypothesis: my calculation for the inverse]`.

### 3.5 Fertility, chrF++, Pearson r, and bootstrap intervals

- **Fertility** = tokens per word. The paper measures it on the **reference translations** (not on the model's output), with the model's own tokenizer. It is fixed before the model runs. `[sourced: App. D]` Example: a 10-word sentence that the tokenizer splits into 17 tokens has fertility 1.7 `[illustrative]`.
- **chrF++** is the translation-quality score the paper reports against the reference translation. The paper does not define it or cite its reference. The following is general background, not from the paper: chrF++ is a character n-gram F-score that also counts word n-grams; higher is better; the score is on a 0–100 scale. `[sourced: App. D for use; background, not from the paper for the definition]`
- **Pearson r** is a correlation between −1 and +1. The paper reports p-values from two-sided tests. For Table 1 it states they are uncorrected and "indicative only with ten tasks". `[sourced: Table 1 caption]`
- **Bootstrap 95% intervals.** The paper resamples items with replacement, 10,000 times, to estimate uncertainty. A group value is the average of its task means. `[sourced: App. A]`

### 3.6 Novelty, surprisal, and new information (NI)

These three quantities are defined per output word, from the input and the task's other outputs.

**Novelty (Eq. 2).** Segment the output into copied runs from the input (matched fragments, chosen greedily as the longest match) and isolated new words. Novelty = (number of segments) / (number of output words). `[sourced: §3.1, Eq. 2]`

Worked example from the paper: a 10-word output made of two matched fragments of 4 and 3 words plus 3 unmatched words has 5 segments, so novelty = 5/10 = 0.5. Novelty approaches 0 for long copied runs and reaches 1 for text written from scratch. `[sourced: §3.1]`

**Surprisal (Eqs. 3–4).** For each word *w* in a task, count how often it occurs across all outputs of that task (*c_t(w)*), with add-one smoothing: P_t(w) = (c_t(w)+1)/(N_t+V_t), where N_t is the total word count and V_t the vocabulary size. The word's surprisal is −log₂ P_t(w), in bits. The output's surprisal is the average over its words. `[sourced: §3.1, Eqs. 3–4]`

The paper's examples: a word that makes up half of all words costs 1 bit (−log₂ 0.5 = 1). A word seen once in a million costs about 20 bits. `[sourced: §3.1]`

**New information (Eq. 5).** NI(y) = novelty(y) × surprisal(y), in bits per word. `[sourced: §3.1, Eq. 5]`

Worked example (illustrative): novelty 0.5 and surprisal 8 bits per word give NI = 4 bits per word. `[hypothesis: illustrative example]`

The paper uses the same logic as NIST's machine-translation metric, which weights n-grams by rarity. `[sourced: §3.1]`

### 3.7 Task groups and the thinking trace

The seven tasks fall into three groups by how strongly the answer is constrained: **reproducing** (answer mostly copied from the input), **chained** (later parts build on earlier ones, as in code or step-by-step math), and **open-ended** (loose specifications). `[sourced: §2 "Tasks"]`

With thinking on, a model writes a reasoning trace ("thinking") and then a final answer. The paper uses the trace as the "input" to the final answer, and asks how much the answer copies from it. `[sourced: §4]`

---

## 4. How cost is measured, and why not wall-clock time

### 4.1 What is counted

- The paper counts one forward pass per **denoising step on a block**: 256 positions for DiffusionGemma, 32 for DreamReasoner. `[sourced: App. A]`
- Output tokens are the model's own tokens up to the first `<eos>`. Special tokens are not counted. `[sourced: App. A; §2]`
- The denominator T is the number of **generated** tokens, not the block capacity. The authors say this lets early stopping within blocks be handled, and keeps cost "directly comparable across different block sizes (e.g., 32 vs. 256 tokens)." `[sourced: §2 "Cost"]`
- The cost is computed for each output, then averaged over the prompts of a task. `[sourced: §2 "Cost"; App. A]`
- With thinking off, DiffusionGemma's count includes the 2 tokens of its empty thinking header. `[sourced: App. A]`

Two consequences that matter for reading the tables:

1. **Averaging rule.** The cost is an average of per-output ratios. That is not the same as passes divided by tokens for the averages. Table C.1's "tokens/pass" column is total tokens over total passes, a ratio of totals. The two can differ, and §9.8 shows that Table D.1's cost column differs from passes/tokens by 1.1 to 2.1 points. `[sourced: §2; Table C.1 caption; hypothesis: my calculation, §9.8]`
2. **Excluded outputs.** Outputs that were still writing when they reached the token limit are left out of the averages, and so are outputs shorter than 5 tokens. §6.3 gives the counts. Protocol: one generation per item with seed 1. A generation that hit the 16,384-token limit was rerun with a 32,768 limit and the same seed, and an empty one was rerun with a new seed. The excluded outputs are those that "still hit the limit" after that, so DreamReasoner's 143 excluded stories probably ran past 32,768 tokens `[hypothesis: my reading of App. C]`. The paper says almost all long outputs are repetition loops. For DiffusionGemma, keeping its 5 excluded code-generation outputs would move that task from 6.21 to 6.4, up and not down. `[sourced: App. C]`

### 4.2 Why passes and not wall-clock time

The paper does not give a dedicated paragraph on this choice. What it states: diffusion speed is "generally reported ... as tokens per forward pass or per second", and "much less is known about how decoding cost behaves on other kinds of text". `[sourced: §2 "Tasks"]` The paper's question is about how many passes the decoder decides to spend, which is a property of the decoder's adaptive choices. `[sourced: Abstract; §1]`

Our reading (`[hypothesis]`): counting passes separates the decoder's decision from hardware, kernels, and batching. It is therefore the quantity the paper can compare across tasks and languages with one fixed setup. But a pass is **not** the same amount of work across models. A pass over a 256-position block is not the same as a pass over a 32-position block. The paper says so itself: "architectural differences affect absolute throughput" (Fig. 1 caption), and "DreamReasoner incurs higher overall decoding costs due to its smaller block size" (§3). `[sourced: Fig. 1 caption; §3]`

### 4.3 What the metric does not capture

- **Compute per pass.** Passes are not FLOPs. Block size, mixture-of-experts routing (DiffusionGemma, about 3.8B active parameters) and the dense model (DreamReasoner, 8.2B) all change the work per pass. `[sourced: Table A.1]`
- **Caching.** The paper does not discuss a KV cache in its method. Caching appears only in the reference list (Fast-dLLM, Wu et al. 2026a). `[sourced: references; absence of discussion checked by search of the full text]`
- **Wall-clock time, latency, tokens per second, throughput.** The paper reports none of these. A search of the full text finds only the phrase "tokens per second" in §2, where it describes what others report. `[sourced: full-text search; §2]`
- **Degenerate outputs.** Repetition loops are cheap to decode, and this can lower the cost of bad output. Appendix C: "Almost all of the long outputs are repetition loops, and loops are cheap to decode. Had we kept them, DreamReasoner's stories would drop from 95.47 to 54.7 and look cheaper than its code." `[sourced: App. C]` A cost number alone can therefore reward a broken generation. A speed claim needs a quality check next to it.
- **Model-specific ceilings.** See §5 for how the step caps bound the cost.

### 4.4 Practical consequence for our project

Our repo's rules count NFE (forward passes) in the single decode loop, and for a KV-cached run they require wall-clock and FLOP-weighted cost as well. `[sourced: AGENTS.md "Research-code conventions"]` This paper supports the passes part of that rule, but it reports no wall-clock number, so it cannot replace the second measurement `[hypothesis]`.

---

## 5. The two models and their native adaptive decoders

Table A.1, reproduced from the paper (`[sourced: Table A.1]`):

| Setting | DiffusionGemma-26B-A4B-it | DreamReasoner-8B |
|---|---|---|
| Weights | `google/diffusiongemma-26B-A4B-it` | `Dream-org/DreamReasoner-8B` |
| Size | 25.8B total, about 3.8B used per token (mixture of experts) | 8.2B (dense) |
| Tokens written at a time (block) | 256 | 32 |
| Most steps allowed per block (256 / 32 tokens) | 48 | 32 |
| How it picks tokens to write | lowest entropy first, up to a total entropy of 0.1 | every token with confidence ≥ 0.9 |

Reading the table:

- Both decode **semi-autoregressively**, block by block. Within a block the model fills several masked positions per step. The number of steps per block is adaptive, capped by the "most steps allowed" value.
- DiffusionGemma's rule commits the lowest-entropy (most certain) positions first, and stops once the total entropy of what it has committed reaches 0.1. DreamReasoner's rule commits every position whose confidence is at least 0.9. These are different adaptive rules, so the two models' costs are not on one common scale.
- **Ceilings `[hypothesis: my calculation]`.** If the step cap were a hard limit, DreamReasoner (32 steps for 32 tokens) could not exceed 100 passes per 100 tokens, which is the AR value. Its story output has cost 95.47, close to that ceiling, and its open-ended tasks sit near it. Table 1, however, reports **101.0** for DreamReasoner abstractive summarization, above 100. So the cap is either not hard, or passes and tokens are counted differently at block edges. The paper does not say which (§14). For DiffusionGemma, a cap of 48 steps per 256 tokens would allow at most 100 / (256/48) ≈ 18.75 passes per 100 tokens if the cap were used throughout, and its highest task value is 11.43. The cap is therefore not the binding constraint on average.
- The paper states both models were run "with their published decoding settings". `[sourced: App. A]`

---

## 6. Task analysis (§3)

### 6.1 The tasks

Table B.1, condensed. The item count is what was used in the runs. `[sourced: Table B.1]`

| Group | Task | Data | Items per model |
|---|---|---|---|
| Reproducing | Grammar fix | W&I+LOCNESS v2.1, BEA-2019 dev, whole essays of 80–1,200 words (Bryant et al. 2019) | 317 |
| Reproducing | Extractive summarization | GovReport test set; 300 of 824 reports (Huang et al. 2021) | 300 |
| Chained | Code editing | HumanEvalFix, Python, full set (Muennighoff et al. 2024) | 164 |
| Chained | Code generation | LiveCodeBench, the 300 newest by contest date (Jain et al. 2025) | 300 |
| Chained | Math | MathArena, problems with a final answer, excluding image and proof problems (AIME 2025/2026, HMMT, BRUMO, SMT, CMIMC, APEX) | 255 |
| Open-ended | WildBench | WildBench v2, single-turn items (Lin et al. 2025) | 294 |
| Open-ended | Story | WritingPrompts test set; 300 sampled rows, 280 distinct premises (Fan et al. 2018) | 300 |
| Rewriting (from §3.1) | Translation | WMT23 German-to-English; all documents of 40+ words ("118 of 210" documents) | 118 |
| Rewriting | Clinical note | ACI-Bench, full test sets (MEDIQA-Chat 2023 Task B, Task C, CLEF Task C) | 120 |
| Rewriting | Abstractive summarization | BookSum chapter level; 300 of 669 chapters | 300 |

Total per model: 2,468. `[sourced: Table B.1]` The first seven tasks are in Figure 1. The authors wrote the prompts for the non-benchmark tasks; the prompts are in Appendix B.1. `[sourced: App. B.1]`

Two design checks the authors report: 96.2% of the words in a corrected essay and 95.2% of the words in an extractive summary also appear in the input, so the reproducing tasks really do copy. The extractive prompt asks for as many sentences as the gold summary has (23 at the median). The story prompt asks for 700–900 words. `[sourced: App. B]`

### 6.2 Figure 1, explained

**What it shows.** Forward passes per 100 output tokens for the seven tasks, for both models, with thinking off. An AR model is always at 100 (dotted line). Error bars are 95% bootstrap intervals. `[sourced: Fig. 1 caption]`

**Axes.** The horizontal axis lists the tasks, grouped as reproducing, chained and open-ended. The vertical axis has tick labels 2, 5, 10, 20, 50, 100, which suggests a logarithmic scale (approximate reading from the render). `[approximate reading]`

**Reading.** DiffusionGemma (solid line) rises from about 3.7 on grammar correction to about 11.4 on story generation. DreamReasoner (dashed line) runs from about 22 to about 95, close to the AR line at 100. Both lines rise in the same order across the groups. The paper's conclusion is that "both models follow the same monotonic cost progression from reproducing to open-ended tasks", although the absolute levels differ `[sourced: Fig. 1 caption; §3]`. The cost level differs by model because the block size differs (32 versus 256) `[sourced: §3]`.

![Figure 1: Forward passes per 100 output tokens for seven tasks and two diffusion models](figures/fig1-cost-by-task.png)

*Figure 1 from Fayyaz et al. 2026, arXiv 2610.25835, CC BY-NC-SA 4.0. Reproduced for private team study only (license does not allow redistribution). Cropped from the PDF, content unchanged.*

Figure 1 was checked in the crop above, and its points match Table C.1. DiffusionGemma is a solid blue line with circles, and DreamReasoner a dash-dot green line with triangles. Within the chained group the two models order the tasks differently (see §6.5), so the "monotonic progression" is across the three groups. Values read from the plot are approximate.

### 6.3 Table C.1, reproduced in full

The numbers behind Figure 1. Cost is passes per 100 output tokens (Eq. 1), averaged over the items used. Items that were still writing when they reached the token limit are left out, and so are items with fewer than 5 output tokens. `[sourced: Table C.1 and caption; App. C]`

Column meanings: **items total / used / hit limit / "empty"**. The paper's column header is "empty". According to App. C, the "empty" items are outputs shorter than 5 tokens, and only 2 occurred (both DreamReasoner stories). The paper does not state how the "empty" column relates to the rerun rule in App. C, so we reproduce the column as printed.

| Model | Task | Items total | Used | Hit limit | "Empty" | Cost, mean | 95% CI | Cost, median | Output tokens, mean | Output tokens, median | Tokens per pass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DiffusionGemma | Grammar fix | 317 | 317 | 0 | 0 | 3.72 | [3.58, 3.86] | 3.49 | 282 | 237 | 28.8 |
| DiffusionGemma | Extractive summ. | 300 | 300 | 0 | 0 | 4.34 | [4.21, 4.47] | 4.18 | 874 | 798 | 24.4 |
| DiffusionGemma | Code edit | 164 | 164 | 0 | 0 | 5.03 | [4.76, 5.33] | 4.73 | 405 | 416 | 20.3 |
| DiffusionGemma | Math | 255 | 255 | 0 | 0 | 6.18 | [5.94, 6.41] | 6.00 | 1,340 | 1,130 | 15.0 |
| DiffusionGemma | Code gen. | 300 | 295 | 5 | 0 | 6.21 | [5.96, 6.45] | 5.75 | 1,733 | 675 | 12.1 |
| DiffusionGemma | WildBench | 294 | 294 | 0 | 0 | 8.25 | [7.96, 8.57] | 7.66 | 874 | 847 | 12.4 |
| DiffusionGemma | Story | 300 | 300 | 0 | 0 | 11.43 | [11.30, 11.55] | 11.42 | 1,041 | 1,058 | 8.7 |
| DreamReasoner | Extractive summ. | 300 | 260 | 40 | 0 | 22.05 | [20.85, 23.44] | 19.76 | 4,802 | 4,716 | 4.7 |
| DreamReasoner | Grammar fix | 317 | 317 | 0 | 0 | 22.21 | [21.41, 23.05] | 20.76 | 288 | 242 | 4.7 |
| DreamReasoner | Math | 255 | 250 | 5 | 0 | 52.24 | [50.76, 53.72] | 50.74 | 5,050 | 3,185 | 1.9 |
| DreamReasoner | Code gen. | 300 | 300 | 0 | 0 | 56.50 | [55.15, 57.79] | 59.78 | 2,088 | 1,778 | 1.6 |
| DreamReasoner | Code edit | 164 | 164 | 0 | 0 | 59.94 | [58.65, 61.21] | 60.38 | 783 | 780 | 1.7 |
| DreamReasoner | WildBench | 294 | 238 | 56 | 0 | 78.57 | [75.45, 81.63] | 85.19 | 2,118 | 1,522 | 1.6 |
| DreamReasoner | Story | 300 | 155 | 143 | 2 | 95.47 | [93.69, 96.99] | 98.50 | 1,605 | 1,420 | 1.1 |

Two things to notice:

- For DreamReasoner **story** only **155 of 300** items are used. 143 hit the token limit and were excluded, so the 95.47 is the cost of the 155 that finished. This is a large exclusion. `[sourced: Table C.1; App. C]`
- For DreamReasoner **WildBench**, 56 of 294 items are excluded for the same reason. `[sourced: Table C.1]`

### 6.4 Effort by task group

`[sourced: §3 "Effort across tasks"]`

- DiffusionGemma: average cost 4.0 for reproducing, 5.8 for chained and 9.8 for open-ended tasks. Grammar correction 3.72, story generation 11.43: story tokens are 3.1 times as expensive. `[sourced: §3; Table C.1]`
- DreamReasoner: 22.1, 56.2 and 87.0. The paper writes "a 4.3× spread from cheapest to most expensive". The group values give 87.0 / 22.1 = 3.9, so 4.3 is not a ratio of these three numbers. It matches the task extremes in Table C.1 (story 95.47 / extractive 22.05 = 4.33) `[hypothesis: my calculation]`. `[sourced: §3]`

Our check `[hypothesis: my calculation]`: these group values follow Table C.1's per-task values (for example, DreamReasoner open-ended = (78.57 + 95.47)/2 = 87.02). They do **not** follow Table 1's values for DreamReasoner, which differ for two tasks (§6.6, §14).

### 6.5 Cross-model agreement

The paper's point: two dLLMs with different architectures, sizes and training recipes rank the tasks the same way. The absolute levels differ, but "the relative cost ranking remains identical." `[sourced: §3 "Cross-model agreement"]` Caution `[hypothesis: my calculation from Table C.1]`: the agreement is at the level of the three task groups (reproducing < chained < open-ended), not an identical ranking of the seven tasks. Within the chained group DiffusionGemma orders code edit (5.03) < math (6.18) < code gen. (6.21), while DreamReasoner orders math (52.24) < code gen. (56.50) < code edit (59.94). The two reproducing tasks also swap (DG grammar 3.72 < extractive 4.34; DR extractive 22.05 < grammar 22.21, a gap inside the overlapping CIs). Spearman rho over the seven task costs is about 0.86. Two models and seven tasks do not show that other dLLMs would agree.

### 6.6 Novelty, surprisal and NI (§3.1), with Table 1 reproduced

Table 1 as printed in the paper. The rows are sorted by DiffusionGemma's cost. "Cost" is passes per 100 tokens. Novelty is in percent. Surprisal and NI are in bits per word. Task-type markers in the paper: reproducing, rewriting, chained, open-ended. `[sourced: Table 1]`

| Task | Type | DG cost | DG novelty | DG surprisal | DG NI | DR cost | DR novelty | DR surprisal | DR NI |
|---|---|---|---|---|---|---|---|---|---|
| Grammar fix | reproducing | 3.7 | 14% | 9.1 | 1.30 | 22.2 | 9% | 9.1 | 0.82 |
| Extractive summ. | reproducing | 4.3 | 2% | 9.7 | 0.19 | 21.6 | 13% | 9.7 | 1.25 |
| Code edit | chained | 5.0 | 52% | 7.6 | 3.97 | 59.9 | 81% | 7.5 | 6.01 |
| Translation | rewriting | 6.0 | 95% | 9.3 | 8.90 | 80.5 | 92% | 9.5 | 8.68 |
| Clinical note | rewriting | 6.1 | 77% | 8.7 | 6.69 | 83.8 | 89% | 7.6 | 6.77 |
| Math | chained | 6.2 | 83% | 7.0 | 5.82 | 52.2 | 91% | 7.4 | 6.77 |
| Code gen. | chained | 6.2 | 85% | 7.9 | 6.64 | 56.5 | 90% | 7.5 | 6.78 |
| WildBench | open-ended | 8.3 | 90% | 9.7 | 8.72 | 77.6 | 89% | 9.1 | 7.98 |
| Abstractive summ. | rewriting | 9.5 | 83% | 9.2 | 7.60 | 101.0 | 75% | 8.9 | 6.70 |
| Story | open-ended | 11.4 | 99% | 9.0 | 8.86 | 95.5 | 95% | 8.8 | 8.35 |
| Pearson r with cost | | | +0.72 | +0.18 | **+0.76** | | +0.79 | −0.09 | **+0.85** |
| p-value | | | 0.020 | 0.623 | 0.011 | | 0.007 | 0.800 | 0.002 |

Table 1 caption: for both models, cost correlates most strongly with NI. The p-values are uncorrected and "indicative only with ten tasks". `[sourced: Table 1 caption]`

**Interpretation.** Novelty (how much is new relative to the input) and surprisal (how rare the words are within the task) are only weakly related to each other. For example, math and code generation have high novelty (83% and 85%) but low surprisal (7.0 and 7.9 bits), while abstractive summarization has similar novelty (83%) and higher surprisal (9.2). Their costs differ accordingly (6.2 and 6.2 against 9.5 for DiffusionGemma). `[sourced: §3.1]` The combined NI tracks cost better than novelty alone (r = +0.76 against +0.72 for DiffusionGemma; +0.85 against +0.79 for DreamReasoner). `[sourced: §3.1; Table 1]`

![Figure 2: Decoding cost against new information (NI) for DiffusionGemma](figures/fig2-cost-vs-ni.png)

*Figure 2 from Fayyaz et al. 2026, arXiv 2610.25835, CC BY-NC-SA 4.0. Reproduced for private team study only (license does not allow redistribution). Cropped from the PDF, content unchanged.*

**Figure 2, explained.** This figure plots DiffusionGemma's cost (vertical axis, passes per 100 tokens, roughly 4 to 12, linear) against NI (horizontal axis, bits per word, 0 to 10). Each point is one task, coloured by task type. A least-squares dashed line is drawn. The paper's reading: "Tasks that produce more new information cost more to decode." Points near the bottom-left are grammar fix and extractive summarization. The top-right point is story generation. `[sourced: Fig. 2 caption; approximate reading of the axes]` Figure 2 was visually checked.

**Where the fit fails.** Translation sits below the fit line. Its NI matches story generation (8.90 against 8.86) but it costs 6.0 against 11.4. The paper's explanation: novelty measures surface copying, and translation "reuses the input's content but not its words". Story generation and abstractive summarization sit above the line, because their unpredictability is at the discourse level, which word-level surprisal does not capture. `[sourced: §3.1 "Where it does not fit"]`

**Table 1 check** `[hypothesis: my calculation]`: I recomputed each DiffusionGemma correlation with cost from Table 1's values and reproduced the paper's +0.72, +0.18 and +0.76. The DreamReasoner novelty (+0.79), surprisal (−0.09) and NI (+0.85; 0.855 unrounded) correlations also reproduce. Table 1's DreamReasoner cost column differs from Table C.1 for two tasks (§14). Replacing Table 1's 21.6 and 77.6 by Table C.1's 22.05 and 78.57 leaves the DreamReasoner correlations unchanged at two decimals (novelty 0.786, NI 0.855 either way), so the discrepancy does not affect them.

---

## 7. Copying from one's own thinking (§4)

**Question.** With thinking on, the final answer is generated after the thinking trace. Can the final answer "copy from its own thinking", the way a reproducing task copies from its input? `[sourced: §4]`

![Figure 3: Forward passes per 256-token block in one generation with thinking on](figures/fig3-thinking-blocks.png)

*Figure 3 from Fayyaz et al. 2026, arXiv 2610.25835, CC BY-NC-SA 4.0. Reproduced for private team study only (license does not allow redistribution). Cropped from the PDF, content unchanged.*

**Figure 3, explained.** One generation with thinking on: DiffusionGemma on AIME 2025 problem 2, answered correctly. The horizontal axis is the block index (blocks of 256 tokens, in order). The vertical axis is the number of forward passes spent on that block (0 to about 22). Green bars are thinking blocks, a grey bar is the block where thinking ends, and blue bars are answer blocks. Thinking blocks are uneven, with peaks around 20 passes. The answer blocks are lower and flatter, about 3 to 7. The caption states the averages: 9.8 passes per thinking block and 5.8 per answer block. `[sourced: Fig. 3 caption, §4; approximate reading of the bars]` Figure 3 was visually checked.

Numbers from the example: the model thinks for 10,339 tokens (40 blocks, plus one block shared with the answer), then writes a 1,241-token answer (5 more blocks). Thinking costs 3.81 and the answer costs 2.88. The answer's novelty against the question is 87%, but against the thinking only 15%. The answer "largely rewords parts of the thinking". `[sourced: §4 "An example"]`

![Figure 4: The answer is cheap when it copies the thinking](figures/fig4-answer-vs-thinking.png)

*Figure 4 from Fayyaz et al. 2026, arXiv 2610.25835, CC BY-NC-SA 4.0. Reproduced for private team study only (license does not allow redistribution). Cropped from the PDF, content unchanged.*

**Figure 4, explained.** Each point is one task. The horizontal axis is the answer's novelty relative to the thinking (eq. 2), in percent, 0 to 80. The vertical axis is how much more an answer token costs than a thinking token, in passes per 100 tokens, from about −2 to +2.5. Negative values mean answer tokens are cheaper. The dashed fit line rises. Pearson r = +0.89 (p = 0.001). The reading: the less novel the answer, the cheaper it is compared with the thinking. Grammar fix and extractive summarization are at the bottom-left (about −1.8 and −1.4; §4.1 gives 3.52 − 5.32 = −1.80 and 2.07 − 3.50 = −1.43), with novelty near 1 to 3%. Story generation is at the top-right (about +2.3, novelty about 76%). `[sourced: Fig. 4 caption; §4.1; approximate reading]` Figure 4 was visually checked.

**Across tasks (§4.1).** For grammar correction and extractive summarization, the final answer has novelty of 1% and 3% against the thinking. Its cost is 3.52 against 5.32 for the thinking, and 2.07 against 3.50. Translation, abstractive summarization, math and code generation show the same pattern more weakly. `[sourced: §4.1]`

Within a task, the same pattern holds across generations: the correlation between novelty and the cost gap is positive in all 10 tasks (+0.06 to +0.90) and significant in 7. `[sourced: §4.1]`

Not every task is cheap: code edit and clinical notes (novelty 45% and 30%) cost about the same for the thinking and the answer. WildBench and story writing (novelty 68% and 76% against the thinking) cost **more** for the answer than for the thinking (+0.60 and +2.32). The paper's reading: "The thinking can plan the content, but the sentences are still written for the first time." `[sourced: §4.1]`

**Interpretive limit (ours).** This is a case study with one model and one thinking setting, and the correlation is across ten tasks. `[hypothesis]`

---

## 8. Difficulty and correctness (§4.2)

**Setup.** 160 competition-math problems from AIME I and II, HMMT and CMIMC (sourced from MathArena). Each problem is placed by its position within its contest round (as a rough difficulty proxy, since the authors note that position is "a coarse heuristic, not a strict ordering or a calibrated difficulty measure"). Each round is split into thirds (easy, middle, hard). Each problem runs with five seeds. Thinking is on. `[sourced: §4.2 and footnote 1; Fig. 5 caption]`

**Accuracy by third.** 79% on easy, 57% on middle, 44% on hard. `[sourced: §4.2]`

![Figure 5: Harder problems cost more, and wrong answers cost the most](figures/fig5-difficulty.png)

*Figure 5 from Fayyaz et al. 2026, arXiv 2610.25835, CC BY-NC-SA 4.0. Reproduced for private team study only (license does not allow redistribution). Cropped from the PDF, content unchanged.*

**Figure 5, explained.** Three panels, each plotted against position in round (0 = easiest, 1 = hardest), with 95% bootstrap intervals over problems.

- **(a)** Output tokens. Thinking grows from about 5,000 to about 10,500 tokens (approximate reading). The answer stays near 1,000. So on harder problems the model thinks much longer, while the answer stays about the same length. `[sourced: Fig. 5 caption; approximate reading]`
- **(b)** Passes per 100 tokens. Both thinking and answer become more expensive toward the hard end: thinking from about 5 to about 6, answer from about 4.1 to about 5.5 (approximate readings). Unlike AR models, where every token costs one pass, the cost per token rises with difficulty. `[sourced: §4.2; approximate reading]`
- **(c)** The answer alone, split into correct and wrong. Correct answers stay near 3.9 to 4.2 passes per 100 tokens at every difficulty. Wrong answers start at about 5.7 in the first bin (very wide interval, roughly 4.4 to 6.9), dip to about 4.8, then rise to about 6.3, so the curve is not monotonic (approximate readings). The text's thirds give 5.16 to 6.13. So the rise in (b) comes mostly from wrong answers. `[sourced: Fig. 5 caption; §4.2; approximate reading]` Figure 5 was visually checked.

**Numbers from the text.** The median thinking length grows from 4,416 to 9,710 tokens from easy to hard. Thinking cost rises from 5.00 to 5.89, and answer cost from 4.15 to 5.21. Correct answers cost 3.88 (easy) and 4.02 (hard). Wrong answers cost 5.16 (easy) to 6.13 (hard). `[sourced: §4.2]`

**Counts.** Incorrect final answers: 137 of 244 runs on the hard third, against 62 of 297 on the easy third. `[sourced: §4.2]` `[hypothesis: my calculation]` These counts give accuracy 79.1% on easy (235/297) and 43.9% on hard (107/244), consistent with the paper's 79% and 44%. The middle third's counts are not given.

**Controls.** Controlling for contest, problem position and token counts, incorrect answers need +1.20 extra passes per 100 tokens. With the problem and output length held fixed across seeds, incorrect runs still need +0.83 more. `[sourced: §4.2]`

**Qualitative observation.** When the thinking solves the problem, the final answer retraces the solution. When it does not, the model "seems to keep working while it outputs the final answer". Wrong final answers stop to correct themselves ("wait", "let me re-check") about five times as often as right ones. The appendix section headed "E An Example of Self-Correction" (its figure is numbered F.1; the paper's appendix lettering is inconsistent) gives one example pair, same problem (`brumo_2025-15`) and two seeds: the correct answer (4529) costs 3.8 passes per 100 tokens, the wrong answer (4584) costs 7.0. `[sourced: §4.2; App. F, Fig. F.1; caption]`

---

## 9. Multilingual effort (§5 and App. D)

### 9.1 Setup

- The first 200 English sentences of FLORES-200 (NLLB Team et al. 2024), translated by DiffusionGemma into 25 languages written in 16 scripts. `[sourced: §5; App. D]`
- Thinking off, seed 1, a 4,096-token limit. 200 × 25 = 5,000 generations, all of which finished, so none were excluded. `[sourced: App. D]`
- Fertility is measured on the reference translations, with the model's tokenizer, fixed before the model runs. `[sourced: App. D]`
- For five languages written without spaces (Chinese, Japanese, Thai, Khmer, Burmese), fertility is not defined, so they are excluded from the correlation analysis. Their translation quality is still reported. `[sourced: App. D]`
- Translation quality is chrF++ against the reference. `[sourced: App. D]`
- The paper does not state whether chrF++ is computed per sentence and then averaged, or at corpus level. This is an open detail (§14).

### 9.2 Figure 6 and Figure D.1, explained

![Figure 6: Languages that the tokenizer splits into more pieces also cost more per token](figures/fig6-fertility-cost.png)

*Figure 6 from Fayyaz et al. 2026, arXiv 2610.25835, CC BY-NC-SA 4.0. Reproduced for private team study only (license does not allow redistribution). Cropped from the PDF, content unchanged.*

**Figure 6.** Each point is one target language, for the 20 languages that separate words with spaces. The horizontal axis is fertility (tokens per word, about 1.5 to 4.0). The vertical axis is forward passes per 100 tokens (about 15 to 30). Colour encodes chrF++ (red = low, green = high, colour bar from about 35 to 65). A dashed fit line rises. Title: "r = +0.65 (p = 0.002)". The paper's caption: "Languages that the tokenizer splits into more pieces also cost more per token." Labels show the languages. Spanish sits at the bottom-left, with fertility about 1.7 and cost about 15.7. Its dot is grey, not green: chrF++ 54.5 is mid-scale on the colour bar, while Portuguese and French right beside it are dark green. A vertical line labelled "English" at fertility about 1.4 (approximate reading) marks the source language, which has no cost value. The printed plot title is cut off in the original PDF ("per token: r = +0.65 (p = 0.002)"). Armenian sits at the top-right, with fertility about 4.1 and cost about 24.7, and it is red. `[sourced: Fig. 6 caption; §5; approximate readings of positions]` Figure 6 was visually checked.

**Figure D.1.** The same 25 languages, plotted as tokens per sentence (horizontal, about 30 to 80) against forward passes per sentence (vertical, about 4 to 19). Points are coloured by script. Dashed lines of constant cost mean a point on a higher line needs more passes per token. A vertical line marks English at 28 tokens per sentence, for reference only. The caption says English is "the source language, so it has no cost." `[sourced: Fig. D.1 caption]` ![Figure D.1: Some languages cost more twice: more tokens, and more passes per token](figures/figD1-languages.png)

*Figure D.1 from Fayyaz et al. 2026, arXiv 2610.25835, CC BY-NC-SA 4.0. Reproduced for private team study only (license does not allow redistribution). Cropped from the PDF, content unchanged.*

Figure D.1 was checked in the crop above. The legend has six script colours: Latin, Cyrillic, CJK, Indic, Arabic/Hebrew and other. The dashed lines are labelled 15, 20, 25 and "30 per 100 tokens". Spanish is the lowest point, at (36.4, 5.33).

**Figure F.1** is a text figure, not a plot. It shows two answers to the same math problem, with the start and end of each answer and highlighted self-correction phrases ("Wait", "Actually"). `[sourced: Fig. F.1 caption]`

![Figure F.1: One problem, answered correctly with one seed and incorrectly with another](figures/figF1-self-correction.png)

*Figure F.1 from Fayyaz et al. 2026, arXiv 2610.25835, CC BY-NC-SA 4.0. Reproduced for private team study only (license does not allow redistribution). Cropped from the PDF, content unchanged.*

### 9.3 Table D.1, reproduced in full

Results for each language, averaged over the same 200 FLORES sentences, sorted by forward passes per sentence. Tokens and passes are per sentence. Cost is forward passes per 100 tokens. Fertility (tokens per word) and "vs. En" (length relative to English) are measured on the reference translations. Fertility is not defined for languages written without spaces ("–"). `[sourced: Table D.1 and caption]` The table was visually checked against the render.

| Language | Tokens | Passes | Cost (passes/100 tok.) | Fertility | vs. En | chrF++ |
|---|---|---|---|---|---|---|
| **Spanish** | **36.4** | **5.33** | **15.7** | **1.71** | **1.29** | **54.5** |
| Portuguese | 37.3 | 5.52 | 15.9 | 1.82 | 1.26 | 69.0 |
| Indonesian | 34.7 | 5.57 | 17.4 | 2.03 | 1.16 | 68.4 |
| French | 40.3 | 6.06 | 16.3 | 1.75 | 1.41 | 68.2 |
| Chinese | 32.3 | 6.54 | 21.9 | – | 1.12 | 32.0 |
| Hindi | 38.5 | 7.25 | 20.2 | 1.79 | 1.31 | 54.0 |
| Korean | 41.5 | 7.30 | 19.1 | 2.72 | 1.39 | 36.2 |
| Russian | 40.0 | 7.46 | 20.5 | 2.47 | 1.40 | 56.1 |
| German | 38.5 | 7.58 | 21.0 | 2.04 | 1.34 | 63.7 |
| Japanese | 37.6 | 7.63 | 21.7 | – | 1.24 | 35.9 |
| Arabic | 42.9 | 7.75 | 19.6 | 2.46 | 1.48 | 55.3 |
| Thai | 47.5 | 8.19 | 19.0 | – | 1.65 | 46.6 |
| Tamil | 43.5 | 9.21 | 22.9 | 3.08 | 1.49 | 45.3 |
| Polish | 43.4 | 9.45 | 22.9 | 2.53 | 1.52 | 50.0 |
| Persian | 42.1 | 9.86 | 25.0 | 2.09 | 1.45 | 47.7 |
| Hebrew | 49.0 | 10.96 | 24.0 | 2.97 | 1.73 | 47.8 |
| Ukrainian | 46.3 | 11.57 | 26.9 | 2.69 | 1.64 | 52.6 |
| Finnish | 44.8 | 12.17 | 28.8 | 3.11 | 1.67 | 49.8 |
| Hungarian | 45.4 | 12.42 | 29.5 | 2.79 | 1.70 | 42.0 |
| Greek | 56.9 | 13.03 | 24.3 | 2.82 | 2.22 | 41.3 |
| Khmer | 64.4 | 14.06 | 23.5 | – | 2.85 | 32.1 |
| Burmese | 68.5 | 14.19 | 22.6 | – | 2.42 | 36.8 |
| Sinhala | 68.0 | 14.39 | 22.9 | 3.46 | 2.35 | 36.5 |
| Georgian | 63.2 | 15.14 | 25.9 | 3.95 | 2.32 | 37.4 |
| Armenian | 74.8 | 16.93 | 24.7 | 4.11 | 2.89 | 33.0 |

### 9.4 The Spanish row, column by column

- **Tokens 36.4 per sentence.** The model's Spanish output averages 36.4 tokens per sentence (Fig. D.1 x-axis is "output tokens per sentence"). The English line in Fig. D.1 is at 28 tokens per sentence, "for reference". 36.4/28 = 1.30, close to the "vs. En" value of 1.29, which is measured on the reference translations. The "vs. En" column gives 1.29 `[sourced: Table D.1; Fig. D.1]`.
- **Passes 5.33 per sentence.** Five forward passes per 200-sentence-average Spanish sentence. Spanish is the lowest value in the passes column (Portuguese 5.52 is next) `[sourced: Table D.1; my reading of the column]`.
- **Cost 15.7 per 100 tokens.** The lowest value in the cost column of Table D.1 (Portuguese 15.9 is next) `[sourced: Table D.1; my reading]`.
- **Fertility 1.71.** The lowest fertility of the 20 space-delimited languages in the table (French 1.75, Hindi 1.79 are next) `[sourced: Table D.1; my reading]`.
- **chrF++ 54.5.** This is the number the team asked about (§9.7).

Spanish is therefore the cheapest language in the table on both passes-per-sentence and cost-per-token, and it also has the lowest fertility among the space-delimited languages. The paper does not discuss Spanish individually.

### 9.5 The double multilingual tax

**Definition.** Languages whose words split into more tokens need more tokens per sentence. The paper's claim is that they also need **more passes per token**, so the cost compounds. In the paper's words: "These findings reveal a double multilingual tax in diffusion decoding." `[sourced: §5]`

**The worked example from the paper.** Armenian needs 3.2 times as many passes as Spanish per sentence (16.9 against 5.3). Most of this is token count: 75 against 36 tokens, a ratio of 2.1. The rest is passes per token: 24.7 against 15.7 per 100 tokens, a ratio of 1.57. `[sourced: §5]` `[hypothesis: my calculation]` Multiplying the rounded 2.1 by 1.57 gives 3.3, against 3.2 quoted. Unrounded, 74.8/36.4 = 2.05 and 24.7/15.7 = 1.57 multiply to 3.23, while the passes ratio is 16.93/5.33 = 3.18. The remaining gap is not rounding: the cost column is not exactly 100 × passes / tokens (§9.8).

**What the paper does not measure here.** Its per-token cost is only available for target languages. English is the source and "has no cost" (Fig. D.1 caption). So the paper cannot say how much more a Spanish dLLM output costs than the same content in English. That English comparison is the one our Spanish study needs (§13.3).

### 9.6 Fertility against chrF++ and against cost

- Fertility against cost, 20 languages: r = +0.65 (p = 0.002). `[sourced: §5; Fig. 6]`
- Fertility against chrF++, same 20 languages: r = −0.81. The text says: "Languages that are split more are also translated worse." `[sourced: §5]`

**Our recomputation** `[hypothesis: my calculation]`, from the 20 rows of Table D.1: fertility against cost gives r = 0.651, and fertility against chrF++ gives r = −0.808. Both reproduce the paper's values to the precision reported. Removing Spanish leaves fertility against chrF++ at −0.82, and removing Hindi also leaves it at −0.82. So the chrF++ correlation is not driven by Spanish. The fertility-against-cost correlation falls to 0.61 without Spanish and stays 0.65 without Hindi.

**What the correlations do not show.** They are correlations across 20 languages, one model, one set of 200 sentences and one seed. The paper does not separate fertility from other properties of the languages, such as resource level or script. Several of the highest-fertility languages in Table D.1 are low-resource (for example Armenian, Georgian, Sinhala), so the correlation may partly reflect resource level. `[hypothesis: the confound is our reading; the paper does not test it]`

### 9.7 The Spanish chrF++ question

The team asked why Spanish's chrF++ (54.5) is below Portuguese (69.0) and French (68.2). The question is reasonable. Here is what the paper and our checks show, separated from speculation.

**What the paper says.** It says nothing about Spanish's chrF++ specifically. It reports the number in Table D.1 and uses the language-level correlation in §5. `[sourced: Table D.1; §5]`

**Position of Spanish in the table** `[my reading of Table D.1; hypothesis: my calculation]`:

- Among the 20 space-delimited languages, Spanish is 7th by chrF++ (Portuguese 69.0, Indonesian 68.4, French 68.2, German 63.7, Russian 56.1, Arabic 55.3, Spanish 54.5, Hindi 54.0).
- Among the Latin-script languages in that group (Spanish, Portuguese, Indonesian, French, German, Polish, Finnish, Hungarian), Spanish is 5th of 8. The four above it are Portuguese, Indonesian, French and German. The three below it are Polish (50.0), Finnish (49.8) and Hungarian (42.0).
- Spanish has the **lowest fertility** of the 20 languages (1.71). So the fertility-based fit predicts a high chrF++ for Spanish, not a low one.

**The fit.** A simple least-squares line over the 20 languages, chrF++ = 83.9 − 12.8 × fertility `[hypothesis: my calculation]`, predicts about 62.0 for Spanish. The observed value is 54.5, a residual of about −7.5 points. Portuguese (+8.4), French (+6.7) and Indonesian (+10.4) sit well above the line. Hindi is also well below it (about −7.0), so Spanish is not the only language that falls short of its fertility. Both Spanish and Hindi have the low fertility (1.7–1.8) but a moderate chrF++.

**Possible reasons (all hypotheses; the paper does not test them):**

1. **The reference and the metric.** chrF++ is scored against one reference translation per sentence (`[sourced: App. D]`). A fluent Spanish translation that uses different word choices, a different sentence structure or a different register from the single FLORES reference would score lower, even when it is a good translation. If the Spanish reference is more different from the model's habitual phrasing than the Portuguese or French references are, that would lower Spanish's score. The paper does not check this. `[hypothesis]`
2. **Model-side quality in Spanish.** DiffusionGemma may translate into Spanish less faithfully than into Portuguese or French, for reasons the paper does not study. The paper does not measure this with any other metric, and it does not report a human check. `[hypothesis]`
3. **Noise.** The paper reports one seed and 200 sentences per language, and gives no confidence interval for chrF++. The gap of about 14 points to Portuguese may well be real, but the paper gives no evidence on its stability. `[sourced: App. D: one seed, 200 sentences; absence of chrF++ intervals checked by full-text search]`
4. **Thinking off.** All translations were run with thinking off. Whether thinking changes the Spanish gap is not tested. `[sourced: App. D; hypothesis about the effect]`
5. **Aggregation.** The paper does not say whether chrF++ is averaged per sentence or computed at corpus level. The choice can shift a language's score, and the paper does not report it. `[sourced: absence; §14]`

**What would settle it** (our suggestion): inspect Spanish outputs against the reference by hand for a sample of sentences, rerun with a second reference translation if one exists, add a second metric, and report intervals across seeds. `[hypothesis: suggested checks]`

**Bottom line.** The paper's chrF++ value for Spanish is reported correctly in Table D.1 (we checked it against the render), but the paper gives no explanation for it. Treat Spanish's chrF++ as a single, unexplained number from one model and one reference set, not as a settled fact about Spanish quality.

### 9.8 The cost column does not equal passes divided by tokens

For every row of Table D.1, the cost column is **higher** than passes divided by tokens (100 × passes / tokens). The gap runs from about +1.1 points (Spanish, Portuguese, Polish) to about +2.1 (Hungarian, Armenian). `[hypothesis: my calculation, from Table D.1]` For Spanish: 100 × 5.33 / 36.4 = 14.6, against the printed 15.7.

Our explanation `[hypothesis]`: the cost is the average of per-output ratios (§2 says so), while the tokens and passes columns are averages of counts. For each output, ratios and means of counts do not commute, so the two can differ. The gap is always positive, which fits a mean of ratios being larger than a ratio of means when outputs vary in length. We cannot confirm this without the per-sentence data, which the paper does not publish.

### 9.9 What the multilingual section cannot tell us

- The English cost on the same sentences (§9.5).
- Whether the effect holds for the other dLLM (DreamReasoner was not run on languages).
- Whether it holds with thinking on.
- Whether it holds across seeds or sentence samples (one seed, 200 sentences).
- Whether the effect comes from the tokenizer or the model's training (the paper does not separate them).
- Any word-level or co-reveal analysis: the paper never looks at which tokens are committed in the same step.

---

## 10. Decoding cost as a certainty signal (§6, Figure 7)

**Idea.** A wrong answer costs more passes per token than a right one (§4.2). So the decoding cost of an answer may be a free signal of confidence. The authors weight each candidate answer's vote by how fast it was decoded. The weight is the number of answer tokens per forward pass, which is the inverse of the answer's cost. The thinking is not counted. `[sourced: §6]`

**Setup.** All 255 competition-math problems, five runs each, thinking on, shipped settings. `[sourced: §6; Fig. 7 caption]`

![Figure 7: Weighting each answer by how fast it was decoded beats the plain majority vote](figures/fig7-weighted-vote.png)

*Figure 7 from Fayyaz et al. 2026, arXiv 2610.25835, CC BY-NC-SA 4.0. Reproduced for private team study only (license does not allow redistribution). Cropped from the PDF, content unchanged.*

**Figure 7, explained.** The horizontal axis is the number of answers sampled per problem (1 to 5). The vertical axis is accuracy (%), about 61 to 74. Four lines:

- **one answer** (grey, flat at about 61): no voting, the baseline for a single sample.
- **majority vote** (blue squares): plain majority.
- **vote weighted by 1 / thinking tokens** (pink triangles): the control that weights by inverse thinking length.
- **vote weighted by answer tokens per forward pass** (orange diamonds): the authors' method.

From two answers on, the orange line is highest at every number of answers. At one answer all lines coincide at about 61, since there is nothing to vote on. The paper says the weighted vote "beats the plain majority vote at every number of answers, by 4.2 points with two answers and 2.3 with five." `[sourced: §6; Fig. 7 caption]` Figure 7 was visually checked; the orange value at two answers reads about 65.6 and the blue about 61.4 (approximate readings).

**Numbers from the text.** With five answers, accuracy rises from 71.4% (majority) to 73.7% (weighted). Across 10,000 bootstrap resamples, the 95% interval for the gain is [0.3, 4.5] points. `[sourced: §6]` Weighting by 1 / thinking tokens gives 71.0% with five answers, close to plain majority. At two answers this control sits above plain majority too (approximate reading: about 63.3 against 61.4), so part of the two-answer gain is tie-breaking. A plain majority cannot decide a 1-1 split, and any weight that breaks the tie helps `[hypothesis: my reading of Fig. 7; the paper says the weight "decides it", §6]`. The paper does not say how the plain majority vote breaks ties. The paper's conclusion: "answer decoding speed serves as a reliable, cost-free measure of model certainty." `[sourced: §6]`

**Limits.** One model, one benchmark (math), 255 problems. The interval is reported for the five-answer gain only; the two-answer gain's interval is not in the text. The cost of the weighting is zero only because passes are counted during decoding anyway. `[sourced: §6; our reading]`

---

## 11. Related work (short, §7)

The paper places itself next to four threads. `[sourced: §7]`

- **dLLM interpretability.** Work on when the answer appears before decoding ends (Li et al. 2026b), on intermediate correct answers being overwritten (Wang et al. 2026), on masked dLLMs decoding roughly left-to-right (Li et al. 2026a), and on non-chronological reasoning in uniform diffusion models (Engels et al. 2026). The paper says these explain aspects of decoding "but do not address the computational question of how diffusion language models allocate their forward passes."
- **Data-dependent parallelism.** Speculative decoding is faster on some data than on others (Leviathan et al. 2023; Sandler et al. 2025 on disparate impacts across languages).
- **Adaptive samplers.** ParallelBench (Kang et al. 2026) argues masked-diffusion adaptive samplers "fail to adjust well to task difficulty." The paper notes that ParallelBench does not study uniform diffusion models such as DiffusionGemma.
- **Our reading**: this paper is the first in our folder to combine task, thinking, difficulty and language effects on dLLM pass counts in one study. `[hypothesis: literature scan limited to our folder]`

---

## 12. Conclusions, limitations, and what the paper does not do

### 12.1 The paper's conclusions (§8)

- Copying and light editing cost less per token than open-ended writing, with a 3.1-fold gap between grammar correction and story generation in DiffusionGemma.
- The amount of copying and how common the words are in the task explain part of this difference.
- The same pattern appears within a response: final answers are cheaper when the thinking has already settled what to say.
- Lower-resource languages "pay twice", with more tokens and more passes per token.
- Wrong math answers cost more to decode than correct ones, on the same problem.
- Weighting votes by final-answer decoding speed adds 2.3 percentage points over five-sample majority voting, at no extra cost.
- Future work suggestions include using decoding effort to guide verification, sampling and early stopping, and hybrid models that switch between AR and diffusion decoding. `[sourced: §8]`

### 12.2 Limitations stated by the paper

The paper's own limitations paragraph is short: **few suitable models**. The authors say they could only study two models, because few dLLMs are trained to decode adaptively and are strong enough for reasoning, translation and long-form writing. DreamReasoner appeared in June 2026 and DiffusionGemma in August 2026. Most earlier open models were trained with a fixed number of steps, and adaptive decoding was added later as an inference trick. `[sourced: Limitations section]`

Other limits the paper states in its text:

- Outputs that hit the token limit are excluded, and this exclusion is large for DreamReasoner (§6.3). `[sourced: App. C]`
- Passes are not compute, and the two models have different block sizes (§4.2). `[sourced: §2, §3, Fig. 1 caption]`
- Fertility is measured on reference translations, not on model outputs. `[sourced: App. D]`
- Table 1's p-values are uncorrected and based on ten tasks. `[sourced: Table 1 caption]`
- The difficulty proxy is "a coarse heuristic, not a strict ordering or a calibrated difficulty measure". `[sourced: §4.2 footnote]`

### 12.3 Limitations we see [hypothesis]

These are not stated by the paper. They are our reading.

- **Correlations across few units.** The main claims rest on correlations over 10 tasks (Table 1), 20 languages (Fig. 6), and 2 models. Several are significant at p ≈ 0.01, but the number of units is small.
- **No quality metric for most tasks.** The task analysis measures cost, not output quality. A low cost does not show good output (§4.3, the loop example).
- **One model for most results.** Most findings are for DiffusionGemma with its default decoder. DreamReasoner appears in the task analysis only.
- **Single seed** for the task runs and for the multilingual runs. The math results use five seeds.
- **Word-level measures are crude for some tasks.** The paper says this itself for translation and for story generation (§3.1).
- **No wall-clock time.** Cost is passes; what a user experiences is latency (§4.2).

### 12.4 What the paper does NOT do

This list is explicit because our team needs to know what the paper cannot support:

1. **No AR model is run.** The AR reference is a constant (cost 100) by definition, not a measurement. The paper contains no AR-versus-dLLM quality or speed comparison. `[sourced: §2; full-text search for AR runs]`
2. **No planner comparison.** The paper uses each model's native adaptive decoder. It does not vary the count rule (top-k, threshold or factor) or the grouping rule (co-reveal, one-per-word, word-serial, word-gated, random-paced). It does not test any alternative decoder. `[sourced: §2 "Models"; Table A.1]`
3. **No word-level analysis of co-reveal.** The paper never measures which positions, or which sub-word pieces of one word, are committed in the same step. Its unit is the output token count and the step count. Our H-001 question is therefore outside the paper's measurements. `[sourced: §2 "Cost"; absence checked by full-text search]`
4. **No wall-clock, latency, throughput or FLOP measurement** (§4.3). `[sourced: full-text search]`
5. **No causal test** for any correlation. The fertility, NI and novelty correlations, and the r = +0.89 thinking correlation, are correlational. `[sourced: §3–5; our reading]`
6. **No Spanish-specific analysis.** Spanish appears in one row of Table D.1. The paper does not discuss it. `[sourced: Table D.1; §5]`
7. **No English baseline for the language cost.** English is the source and has no cost in the table. `[sourced: Fig. D.1 caption]`
8. **No analysis of DreamReasoner on languages**, and no multilingual analysis with thinking on. `[sourced: §5; App. D]`
9. **No confidence intervals for chrF++**, and no statement on chrF++ aggregation. `[sourced: App. D; full-text search]`
10. **No quality analysis of the translations beyond chrF++.** `[sourced: App. D]`

---

## 13. Implications for our project [hypothesis]

Everything in this section is our interpretation and is marked `[hypothesis]`. None of it has been tested.

### 13.1 H-001 (co-reveal breaks words)

H-001 says: co-revealing several sub-word pieces of one word in the same step breaks Spanish words. The paper does not test that. What it does give us:

- **Mechanism, partly consistent.** The paper's adaptive decoders commit tokens by confidence. If a sub-word piece of a word is uncertain, the decoder tends to commit fewer tokens in that step. The paper's finding that high-fertility languages need more passes per token is consistent with this: more pieces per word means more uncertain steps `[hypothesis]`. This does not show that committing sub-word pieces together breaks the word, and the paper does not measure it.
- **Quality under the native decoder.** The paper's chrF++ correlation (−0.81 with fertility) is evidence that fertility goes with lower translation quality under the native decoder. It is correlational and confounded with resource level (§9.6). It is weak evidence for a fertility-dependent quality cost, and it is not evidence about co-reveal specifically `[hypothesis]`.
- **A direct test is still needed.** Hold the decoder's count rule fixed and vary only the grouping rule (for example, co-reveal against one-per-word) on Spanish text. Measure broken words, as in our smoke test. The paper gives no such comparison, so our experiment is the first of its kind in this folder `[hypothesis]`.
- **A possible reading of a threshold rule.** A confidence-threshold rule such as DreamReasoner's (commit everything at or above 0.9) could commit sub-word pieces of one word in the same step, if the model is confident about several of them. Whether that breaks words is H-001's question. Whether the rule behaves like our "threshold" count rule with a co-reveal grouping is a mapping we have not checked against the paper. Per `AGENTS.md`, planner-to-family mappings must be checked before asserting them, so we make no assertion here `[hypothesis]`.

### 13.2 Bridging the paper's cost to our smoke numbers

The paper says cost = 100 / TPF (§2). Our smoke note reports tokens per step as "tokens kept divided by steps that revealed something" `[measured: ../../../vault/30-experiments/2026-10-26-h001-smoke.md]`. These are not identical: the paper counts all denoising passes, and our smoke counts steps that revealed something. So the conversion below is approximate:

| Our smoke run (measured) | Tokens per step, ours | Equivalent cost, 100 / TPF `[hypothesis: my calculation]` |
|---|---|---|
| Qwen3-0.6B, 256 steps (reference) | 1.00 | 100 |
| Qwen3-0.6B, 128 steps | 1.99 | 50.3 |
| Qwen3-0.6B, 64 steps | 3.92 | 25.5 |
| Fast-dLLM v2 1.5B, τ = 1.0 (reference) | 1.00 | 100 |
| Fast-dLLM v2 1.5B, τ = 0.9 | 1.15 | 87.0 |
| Fast-dLLM v2 1.5B, τ = 0.7 | 1.27 | 78.7 |

Caveat: these numbers are on 10 prompts, one seed, and the broken-word metric is unvalidated (see the smoke note). The conversion does tell us where our settings sit on the paper's scale. For example, our Qwen3 64-step run is at about 25 passes per 100 tokens, which is far above every DiffusionGemma task cost in Table C.1 (3.7 to 11.4) and close to DreamReasoner's reproducing-task costs (about 22). The models, block sizes and decoders differ, so this places our setting on the scale and is not a like-for-like comparison. `[hypothesis: my calculation]`

### 13.3 An AR-versus-dLLM Spanish comparison

For an AR model the pass cost is 100 for any language, by definition. So an AR model's pass count shows no language effect at all. Any language effect on speed for AR comes from the tokenizer, through the number of tokens per sentence: Spanish needs about 1.3 times English's tokens in this paper's tokenizer (Table D.1, "vs. En" = 1.29) `[sourced: Table D.1]`.

For a dLLM the total cost of a Spanish output has two parts `[hypothesis]`:

- the token ratio (Spanish against English tokens for the same content), and
- the passes-per-token ratio (Spanish against English passes per token).

The paper measures only the first part, for DiffusionGemma, and only as a ratio over its own tokenizer. The second part for Spanish against English is **missing**, because the paper does not run English as a target. So our Spanish comparison has to measure both, on the same content, for each dLLM, or it cannot separate the two effects.

Expected direction `[hypothesis, untested]`: if Spanish's passes per token are low (the paper's Spanish value is the lowest of its table), the dLLM's Spanish penalty may be smaller than for high-fertility languages, and it may be closer to the AR token penalty. The paper gives no English number to check this against.

### 13.4 Tokenizer fertility for our models

The paper's fertility values are for DiffusionGemma's tokenizer. Our models (Qwen3, Llama-3, LLaDA, Dream, Fast-dLLM) have different tokenizers, so the fertility of Spanish differs by model and must be measured with each model's tokenizer `[hypothesis]`. The paper's 1.71 for Spanish does not transfer to our models.

### 13.5 Stage 2 (planners at matched compute)

The paper's §6 idea (weighting votes by decoding speed) is a possible tool for Stage 2 comparisons, but the team should not adopt it before our own planners are measured `[hypothesis]`. Any use would also need the answer-only decoding-cost measure to be defined for our planners, since the paper's version depends on thinking-trace decoding (§6).

---

## 14. Discrepancies and open questions

Each item is either a discrepancy within the paper, a point the paper does not answer, or a check we could not complete.

1. **Table 1 versus Table C.1, two DreamReasoner values.** Table 1 gives 21.6 for extractive summarization and 77.6 for WildBench. Table C.1 gives 22.05 and 78.57. Both tables say they exclude items that hit the token limit. The paper's text group averages (22.1 for reproducing, 87.0 for open-ended) match Table C.1's values, not Table 1's. `[sourced: Table 1; Table C.1; §3; hypothesis: my calculation from the group averages]` The paper does not explain the difference. We suggest the Table 1 values may come from a different item set or an earlier run `[hypothesis]`.
2. **Table D.1 cost column versus passes over tokens.** As §9.8 shows, the printed cost is 1.1 to 2.1 points above passes/tokens on every row. The likely cause is the averaging rule (mean of per-output ratios) `[hypothesis]`. The paper does not state this.
3. **"3,860 generations in total" (App. C).** This equals 7 tasks × 2 models × the Table C.1 item totals (1,930 × 2). The three rewriting tasks add 538 items per model (Table B.1), which the paper does not add to this count. Whether the rewriting runs are included elsewhere is not stated `[hypothesis: my calculation]`.
4. **Table B.1, translation row.** Resolved against the page image: the row reads "all documents of 40 words or more (118 of 210), grouped into documents", n = 118. `[sourced: Table B.1]`
5. **Cost above 100 for DreamReasoner abstractive summarization (Table 1: 101.0).** Above the AR value of 100, which a hard cap of 32 steps per 32 tokens would not allow (§5). The paper does not comment `[sourced: Table 1; hypothesis: my calculation]`.
6. **DreamReasoner story: 143 of 300 items excluded** (Table C.1). The paper keeps the main figure at 95.47 but does not discuss how much a different exclusion rule would change the task average `[sourced: Table C.1; App. C]`.
7. **Spanish chrF++ 54.5, unexplained.** §9.7.
8. **chrF++ details missing.** Definition, aggregation (sentence or corpus level), and intervals are not reported `[sourced: App. D; absence]`.
9. **Fig. 6 correlation set.** The paper says r = +0.65 over "the 20 languages written with spaces between words", which we reproduced from Table D.1 `[hypothesis: my calculation]`. The paper does not say which of the 25 languages are in the fit when fertility is defined but the language is not space-delimited, but that does not arise here.
10. **§4.2 counts.** The hard third has 244 runs and the easy third 297. Thirds of equal numbers of problems need not give equal numbers of runs, so this is probably not an error, but the paper does not explain the counts `[sourced: §4.2; our reading]`.
11. **Open questions for us:**
    - How exactly does DiffusionGemma's entropy rule work (Table A.1 gives only a phrase)?
    - What does DreamReasoner do when no token reaches the 0.9 threshold? The paper does not say.
    - What is the English cost for the same sentences, for each dLLM?
    - Does the fertility relation hold with other tokenizers and other dLLMs?
    - Does the fertility relation hold within language families, which would separate tokenizer from resource effects?
    - Does pass cost correlate with translation error at sentence level?

---

## 15. Glossary

- **Autoregressive (AR) model.** A model that generates one token per forward pass, left to right.
- **Block diffusion / semi-autoregressive decoding.** Output produced in blocks, left to right, with the tokens inside a block filled in parallel.
- **Chained task.** A task where later parts of the answer depend on earlier parts (code, step-by-step math).
- **chrF++.** A character n-gram translation score that also counts word n-grams, against a reference translation (background; not defined in the paper).
- **Cost (Eq. 1).** Forward passes per 100 output tokens. AR = 100.
- **Denoising step.** One call of the network during diffusion decoding, which may commit several tokens.
- **Fertility.** Tokens per word, from a tokenizer, measured on the reference text.
- **Forward pass.** One call of the neural network.
- **Novelty (Eq. 2).** Segments per output word, where a segment is a copied run or a new word. Near 0 for copied text, near 1 for text written from scratch.
- **NI (new information, Eq. 5).** Novelty times surprisal, in bits per word.
- **Open-ended task.** A task with loose specifications, such as a story or a user query.
- **Reproducing task.** A task where the answer is mostly copied from the input.
- **Surprisal (Eq. 4).** Average −log₂ of a word's smoothed frequency within the task, in bits. High for rare words.
- **Thinking (reasoning trace).** Text the model generates before the final answer, when thinking is on.
- **TPF (tokens per forward pass).** Tokens divided by passes. Cost = 100 / TPF.

---

## 16. Discussion questions for the team

1. The paper's cost counts passes and ignores per-pass compute. For our Stage 2 comparison, should our primary measure be passes, wall-clock, or both? What would change the answer?
2. Spanish is the cheapest language in the paper's table and has the lowest fertility, yet its chrF++ is 7th of 20. What would you check first to decide whether this is a metric artifact, a model problem, or noise?
3. The paper's cost goes down when a model copies. Could a planner that copies well look cheap while producing bad output? What quality check should accompany any speed claim?
4. For an AR-versus-dLLM Spanish comparison, which English baseline do we need, and how many prompts would we need to separate the token effect from the pass effect?
5. The paper's threshold-type decoder commits everything above a confidence cut-off in one step. How would you design an experiment that tests H-001 on that rule, without confounding it with the count rule?
6. The paper's cost ceiling for DreamReasoner is near 100 (Table 1 gives 101.0 for one task). What does a cost near the AR value tell us about how sequential a decoder has become?
7. Is the "decoding speed as certainty" idea (§6) worth testing on our own math or code outputs, given that it depends on the thinking trace?

---

## 17. Verification checklist

Checked against the PDF (by the writing agent, 2026-10-31):

- [x] Title, authors, arXiv identifier, version (v1) and date (19 Oct 2026), from the PDF first page and the arXiv abstract page.
- [x] License: CC BY-NC-SA 4.0, from the arXiv abstract page "view license" link. Consequence: figures embedded for private team study only.
- [x] Table A.1 (decoder settings), read from the rendered page.
- [x] Table 1, read from the rendered page; the Pearson values reproduced from the table values.
- [x] Table C.1, values read from the text extraction; the group averages (4.0, 5.8, 9.8; 22.1, 56.2, 87.0) reproduced from it.
- [x] Table D.1, read from the rendered page. The Spanish row (36.4, 5.33, 15.7, 1.71, 1.29, 54.5) confirmed visually.
- [x] Table B.1 totals (2,468 per model) reproduced from the item counts.
- [x] Figures 1–7, D.1 and F.1 cropped from the PDF and checked against their captions and the text descriptions (second-agent review).
- [x] r = +0.65 (cost against fertility) and r = −0.81 (chrF++ against fertility) reproduced from Table D.1 (20 languages).
- [x] Armenian/Spanish ratios (3.2, 2.1, 1.57) reproduced from Table D.1.
- [x] Averaging rule for cost (§2) and the cost-column gap (§9.8) checked against Table D.1 arithmetic.
- [x] Full-text searches: no wall-clock, latency, throughput or FLOP numbers; no KV-cache method; no chrF++ intervals; no AR-model runs.

Not checked, or checked only partly:

- [x] Figure D.1 visually (second-agent review).
- [x] The second Table B.1 denominator (translation row): "118 of 210" (second-agent review).
- [ ] Exact values on the axes of Figures 4 and 5 (we give approximate readings only).
- [ ] The 2-answer interval in §6 (not reported in the text).
- [x] Second-agent review against the PDF: done 2026-10-31 (Sonnet, high effort); its fixes were applied.
- [ ] Human review. Not yet done.

Not verified by us, and cited only as the paper's own claim: all the reference-list citations (for example, Arriola et al. 2025, Muennighoff et al. 2024), the external benchmark construction, and the DreamReasoner and DiffusionGemma model details beyond Table A.1.
