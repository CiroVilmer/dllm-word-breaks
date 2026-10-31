---
type: paper
status: draft
created: 2026-10-31
updated: 2026-10-31
author: ciro
written_by: claude-code
tags: [paper, summary, dllm, fast-dllm, kv-cache, parallel-decoding, threshold, factor, planner, baseline, issue-12]
stage: both
source: "Wu et al. (2025): Fast-dLLM: Training-free Acceleration of Diffusion LLM by Enabling KV Cache and Parallel Decoding. arXiv:2505.22618v3. https://arxiv.org/abs/2505.22618"
arxiv_id: "2505.22618"
verified_against_pdf: false
related: ["[[fast-dllm-v1]]", "[[count-rule]]", "[[grouping-rule]]", "[[nfe]]", "[[planner]]", "[[H-001-co-reveal-broken-words]]", "[[stage-2-efficient-planners]]", "[[open-questions]]", "[[glossary]]", "[[ADR-0007-claims-and-evidence]]"]
---

# Wu et al. (2025): Fast-dLLM, a training-free KV cache and confidence-aware parallel decoding for diffusion LLMs

> **No human review yet.** An agent (Claude Code) wrote this summary from a full read of the PDF (22 pages, arXiv v3, 3 July 2025). Numbers in the tables were copied from the PDF text layer and checked against rendered pages. Values read off a plot are marked "approximate reading". Figures 1, 2, 3, 4, 5, 7, 8 and 9 are cropped from the PDF into `figures/` for private team study only (see §1). A second agent reviewed this summary against the PDF (2026-10-31) and its fixes were applied; a human review is still pending. Do not cite this summary as a source: cite the paper.

Claim markers used in this note:

- `[sourced: Wu et al. 2025, §x / Fig. y / Table z / Alg. 1 / App. x]`: stated by the paper at that place. Values read off a plot are marked `approximate reading`.
- `[measured: link]`: our own measurement, with a link to the experiment note. There are few of these in this note, because the paper is not about our planners.
- `[hypothesis]`: our interpretation, not verified. Derived arithmetic is marked `[hypothesis: my calculation]`. Arithmetic on printed values is still our arithmetic.

Companion notes: the code-level reading of the same paper is in [fast-dllm-v1](../../../vault/10-research/papers/fast-dllm-v1.md) (agent-written, not human-reviewed). This summary does not repeat its code analysis. I checked its paper-number claims (Tables 1, 2, 4, 5, 8, 11, 12, Fig. 5 labels, Theorem 1) against the PDF and they agree; its code claims are not checked here.

---

## 1. Record

| Field | Value |
|---|---|
| Title | Fast-dLLM: Training-free Acceleration of Diffusion LLM by Enabling KV Cache and Parallel Decoding |
| Authors | Chengyue Wu (HKU, NVIDIA; equal contribution), Hao Zhang (NVIDIA; equal contribution), Shuchen Xue (independent researcher), Zhijian Liu, Shizhe Diao, Ligeng Zhu (NVIDIA), Ping Luo (HKU), Song Han (NVIDIA, MIT), Enze Xie (NVIDIA) `[sourced: p.1]` |
| Version read | v3, PDF stamp "arXiv:2505.22618v3 [cs.CL] 3 Jul 2025". The arXiv abstract page lists v1 as submitted 28 May 2025 `[sourced: arXiv abs page, checked 2026-10-31]`. I did not compare v1 with v3. |
| Link | https://arxiv.org/abs/2505.22618. Code: https://github.com/NVlabs/Fast-dLLM (linked on p.1). Local PDF: `literature/pdfs/2505.22618-fast-dllm.pdf` (git-ignored). |
| Licence | **CC BY-NC-ND 4.0.** The arXiv abstract page (checked 2026-10-31 at https://arxiv.org/abs/2505.22618) links "view license" to `licenses/by-nc-nd/4.0/`. Page 1 of the PDF also prints "© 2025 NVIDIA. All rights reserved." |
| Venue | None printed on the pages read. The header shows only the arXiv stamp. `[sourced: p.1]` |
| Paper type | Method plus empirical study. The method is training-free inference: no weights are changed. It also has one theorem (Theorem 1) with a proof in Appendix A. |
| Models | LLaDA-8B-Instruct (Tables 1, 4, 5; Figs. 4, 5), LLaDA-1.5 (Table 12), Dream-Base (Table 2; the text cites Dream [36], the 7B reference), LLaDA-V, a vision-language variant (Table 3, Tables 9–10). A LLaMA autoregressive model is compared in Fig. 9 (App. C.5), where it is not named; Fig. 1(a) names LLaMA-3-8B. `[sourced: §4.1, Fig. 1(a), App. C.5]` |
| Hardware | NVIDIA A100 80GB for all experiments `[sourced: §4.1]`. App. C.5 (Fig. 9) uses an A100 too, with prefill 256 `[sourced: App. C.5]`. |
| Benchmarks | GSM8K (5-shot main; 8-shot in Tables 4–5), MATH (4-shot), HumanEval (0-shot), MBPP (3-shot). Multimodal: MathVista and MathVerse (LLaDA-V). Evaluation with the lm-eval library `[sourced: §4.1]`. |
| Speed metric | "average number of output tokens generated per second, calculated over the full sequence until the end-of-sequence (<eos>) token is reached" `[sourced: §4.1]`. Note: this is tokens per second, not latency and not forward passes. See §3.6 and §8. |
| Seeds and repeats | None reported. No "seed", "repeat" or "variance" appears in the main text. The only confidence interval is in Fig. 7 (App. C.4), and it is across samples within one run `[sourced: text search]`. |
| Why we read it | It defines the `threshold` and `factor` count rules that our planners use, and it is the reference for the threshold rule (the team glossary calls threshold the co-reveal baseline). It also defines the speed metric most dLLM papers use. |

**Licence and figures.** The licence is CC BY-NC-ND 4.0. The team decided to include figures even for NC/ND papers, because the repo is private and these summaries will not be published. Figures 1, 2, 3, 4, 5, 7, 8 and 9 are therefore cropped from the PDF into `figures/` (Fig. 6, a LLaDA-V captioning example, is not included), and each is also described in words in §5. The licence does not allow redistribution: remove `figures/` before any publication of this repo or note. The PDF is in `literature/pdfs/`, where anyone on the team can open the figures.

---

## 2. The question and why it matters for our project

**The paper's question.** Open diffusion LLMs such as LLaDA and Dream are often slower in practice than autoregressive (AR) models. Wu et al. name two causes: (a) they have no KV cache, because they use bidirectional attention; and (b) output quality falls when several tokens are decoded in the same step. `[sourced: §1, p.1–2]`

**The two contributions.**

1. A **block-wise approximate KV cache** (PrefixCache, and DualCache which also caches the masked suffix). The sequence is decoded in blocks from left to right; the cache is reused inside a block and refreshed after each block. `[sourced: §1, §3.2]`
2. **Confidence-aware parallel decoding**. At each step, reveal every masked position in the current block whose confidence passes a threshold `τ`. The **factor** variant chooses how many positions to reveal from the sorted confidences. `[sourced: §3.3, Alg. 1]`

**Why it matters for us.**

1. The `threshold` and `factor` rules are count rules in our taxonomy (see [count-rule](../../../vault/10-research/concepts/count-rule.md)). Our glossary defines threshold as the co-reveal baseline `[sourced: vault/_meta/glossary.md]`. So this paper defines the rule we compare against.
2. Its speed metric (tokens per second to EOS) is the one many dLLM papers report. Our `AGENTS.md` asks us to count forward passes (NFE) in the loop, and to report wall-clock when a KV cache is used. The paper gives almost no forward-pass counts, so we need to translate between the two (§3.6 and §9).
3. Issue #12 asks how to compare dLLMs with AR models: a quality-versus-speed curve, batch 1 and the largest feasible batch, and a strong AR baseline. This paper mostly reports single points at batch 1. Its only batch-size experiment is Fig. 9, which is cache-only and uses short generations (§5.11). It does sweep the threshold (Fig. 5) and the factor (Fig. 8). `[hypothesis: my reading of the protocol in issue #12]`

**Limits for our project.** The paper uses English benchmarks and two dLLMs of 7–8B parameters. It has no Spanish, no multilingual test and no analysis of sub-word pieces. It compares only against fixed-k decoding, not against other planners. We cannot take its numbers as results for Spanish or for a 0.6B or 1.5B model. `[hypothesis]`

---

## 3. Concepts needed, explained from scratch

### 3.1 Masked diffusion generation

A masked diffusion model (MDM) is trained to recover masked tokens. At generation time, the answer starts as a run of `[MASK]` tokens after the prompt. The model then fills them in over several steps. At each step, for every masked position, it outputs a probability distribution over the vocabulary. The decoder chooses some positions and fills them; the rest stay masked and are predicted again at the next step. `[sourced: §2.1–2.2]`

Standard LLaDA decoding fills the **k most confident** masked positions per step, with k fixed. The paper calls this top-k: "Instead of selecting the tokens with top K confidence to decode as in LLaDA" `[sourced: §1]`. With k = 1 the model reveals one token per forward pass, as an AR decoder does, but it still predicts every masked position in each pass and picks the position by confidence, not left to right. Figs. 5 and 8 call this the "non-parallel baseline (1 token/step)".

### 3.2 Confidence

For a masked position `i`, the paper defines the confidence as the largest probability in its predicted distribution: `c^i = max_x p_θ(x^i | ·)`, "e.g., the maximum softmax probability" `[sourced: §3.3; Alg. 1 line 7]`.

Example: a position whose distribution is [0.97, 0.02, 0.01] over three candidate tokens has confidence 0.97. The confidence is a **marginal** for that one position. It says nothing about what the other masked positions will become. That gap is the subject of §3.3.

### 3.3 Why naive parallel decoding fails: the independence problem

If the decoder fills several positions in one step, it samples each one from its own marginal distribution, as if the positions were independent. The paper writes this as the product of marginals, `q = Π_j p_j(X_{i_j} | E)`, while the model's true joint distribution `p(X | E)` can have dependencies. For two positions, the true joint factorizes as `p(x_1, x_2) = p(x_1) p(x_2 | x_1)`, and the product uses `p(x_1) p(x_2)`, which drops the dependence on `x_1`. `[sourced: §2.2, p.3–4, and §3.3, p.5]`

**Worked example (my illustrative numbers, after the paper's example, which it attributes to prior work).** The prompt asks for the two English words of a poker hand. Two masked positions: the first word and the second word.

True joint distribution (only these four combinations are possible):

| | card | pair |
|---|---|---|
| high | 0.5 (high card) | 0 (high pair) |
| two | 0 (two card) | 0.5 (two pair) |

Marginals: first word, high 0.5 and two 0.5; second word, card 0.5 and pair 0.5.

Parallel decoding samples the two words independently from the marginals. Each of the four combinations then has probability 0.5 × 0.5 = 0.25. Half the time it produces "high pair" or "two card", which have joint probability zero. The greedy version (take the argmax of the product) sees four equal values and can pick either impossible combination.

The paper's own example is "high card" versus "high house" for the same kind of case. `[sourced: §2.2]`

**Why it gets worse with more positions.** Each extra revealed position adds one more way for the product to differ from the joint. The paper says the issue "is more problematic when a large number of tokens are unmasked simultaneously" `[sourced: §2.2]`.

**Why high confidence helps (the paper's intuition).** If each marginal is close to 1, the product is close to the joint, because there is little left to be wrong about. Theorem 1 (§4.3) makes this precise.

### 3.4 KV cache, and why bidirectional attention breaks it

In an autoregressive model, each token attends only to earlier tokens (causal attention). Each token produces a key (K) and a value (V) vector per layer. Because earlier tokens never see later ones, their K and V never change, so they can be stored in a **KV cache** and reused. Each new token then costs one query against the stored keys and values. `[hypothesis: standard background, not from the paper]`

Diffusion models use full (bidirectional) attention: every position attends to every other position. When a masked position is revealed, the K and V of all other positions change in every layer. So a standard cache is not valid, and the paper says: "the bidirectional nature of attention ... precludes a fully equivalent KV Cache" `[sourced: §1, p.1]`. Open diffusion models "do not support key-value caching" `[sourced: §1]`. The paper's answer is an approximation: freeze the K and V at the start of a block (§4.1).

### 3.5 Block-wise decoding

The answer is split into blocks of consecutive positions; Alg. 1 calls the block size `B` (p.6). The paper credits Block Diffusion (Arriola et al., ref. [1]) with generating block by block so keys and values of finished blocks can be stored and reused `[sourced: §5.2]`. Blocks are decoded left to right, as in an AR model. Inside a block, the positions are filled in parallel over several steps, as in a diffusion model. This makes the prefix (prompt plus finished blocks) fixed, which is what makes caching possible. The paper uses a default block size of 32 `[sourced: §4.1]`.

### 3.6 Two ways to measure speed: tokens per second and forward passes

- **Tokens per second** (the paper's metric): output tokens divided by total wall-clock time to EOS `[sourced: §4.1]`. It mixes three things: the number of forward passes (steps), the cost of each pass, and the length of the output.
- **Forward passes (NFE, number of function evaluations)**: how many times the model is called. The paper reports steps in Fig. 5(b), in Table 8 (one example) and in Fig. 1(c). It never reports forward passes as its main metric.
- **Tokens per step**: output tokens divided by the number of steps. Reported in Fig. 1(b) and Fig. 5(a).

Example of why the metric matters. Method X produces 10 tokens in 2 steps, each step costing 0.1 s: 0.2 s, so 50 tokens/s. Method Y produces the same 10 tokens in 10 steps, each step costing 0.05 s: 0.5 s, so 20 tokens/s. Here X is faster (50 against 20 tokens/s) even though each of its steps costs twice as much. Tokens per second alone does not tell which effect (fewer steps or cheaper steps) produced a speedup. In the paper, parallel decoding reduces steps and the cache reduces cost per step, so the two effects are not separated by tokens per second. §5.2 shows how to separate them with the paper's own printed values.

### 3.7 Notation of Theorem 1

- `E`: the conditioning context: the prompt plus the tokens already generated. `[sourced: §3.3]`
- `i_1, …, i_n`: the n positions to predict in this step. `X = (X_{i_1}, …, X_{i_n})`.
- `p(X | E)`: the model's joint distribution over the n positions. `p_j(X_{i_j} | E)`: the marginal for position `j`. `q(X | E) = Π_j p_j(X_{i_j} | E)`: the product of marginals, which is what parallel decoding samples from.
- `ε`: the marginal of the target token at each position is above `1 − ε`.
- Total variation distance (TV): half the L1 distance between two distributions, a number between 0 and 1.
- Forward KL divergence `D_KL(p‖q)`: an information-theoretic gap between p and q, in nats.
- Binary entropy `H_b(ε) = −ε ln ε − (1−ε) ln(1−ε)`.

---

## 4. Method, section by section

### 4.1 Block-wise approximate KV cache (§3.2, Fig. 2, Fig. 3, Alg. 1)

**What is cached, in each variant.** `[sourced: §3.2, Fig. 2, Alg. 1 line 6]`

- **Start.** The K and V of the prompt are computed once and reused for the first block.
- **PrefixCache.** The cache holds the K and V of the prompt and the finished blocks (the "prefix"). In each step of the current block, the model runs on the current block and the still-masked suffix that follows it (`x^{[s,:)}` in Alg. 1 line 6), with the prefix taken from the cache. So the suffix is still recomputed at each step.
- **DualCache.** The cache also holds the K and V of the suffix. Under block decoding the suffix is entirely `[MASK]`. In each step the model runs only on the current block (`x^{[s,e)}` in Alg. 1 line 6), with the prefix and suffix taken from the cache. The paper says "DualCache results in further acceleration" `[sourced: §3.2]`.

**When the cache is refreshed.** Inside a block, the cached values are reused for all steps of that block. After the block is finished, the cache is updated for **all** tokens, not only the new ones (`Alg. 1 line 19`; "we update the cache for all tokens (not just the newly generated ones)" `[sourced: §3.2]`). The paper says this update "can be performed jointly with the decoding step, so compared to not using caching, there is no additional computational overhead" `[sourced: §3.2]`. So the main method refreshes **once per block**.

The LLaDA-V variant does something different. It keeps one block of 96 tokens and refreshes the cache every `r` steps, for r from 2 to 32, because small blocks lowered its accuracy (§5.6) `[sourced: App. C.1, Tables 9–10]`.

**Why it is approximate.** Under bidirectional attention, the prefix's K and V depend on the block tokens. As the block fills in, those K and V would change slightly at every step, but the cache keeps the values from the start of the block. The paper states: "This approach results in an approximate decoding process, due to the use of full attention in masked diffusion models" `[sourced: §3.2]`. The cost of the error is not measured directly. It is visible only through the accuracy columns of Tables 1, 2, 4 and 5.

**The evidence the paper gives (Fig. 3).** The heat maps show the cosine similarity between the K/V of two inference steps, for LLaDA-Instruct, averaged over prompt tokens (Fig. 3a) or over the last block (Fig. 3b, used to stand in for suffix tokens). Approximate readings from the colour bars: the prompt block runs from about 0.84 to 1.00, the last block from about 0.88 to 1.00. Similarity is high near the diagonal, that is, for adjacent steps (red boxes). The prompt heat map is annotated "Cosine similarity is very low when (i, j) are far apart". `[sourced: Fig. 3, approximate reading]` So the approximation is good for adjacent steps and poor for distant ones. The paper does not say how far apart two steps must be before the cache error matters for accuracy.

![Figure 3: KV activation cosine-similarity heatmaps across inference steps (a: prompt block, b: last block)](figures/fig3-kv-similarity-heatmaps.png)

*Figure 3 from Wu et al. 2025, arXiv 2505.22618, CC BY-NC-ND 4.0. Reproduced for private team study only (license does not allow redistribution). Cropped from the PDF, content unchanged.*

Reading guide: both axes are inference steps (about 0–128 in (a), 0–96 in (b)). Colour is the cosine similarity between the K/V activations of step i and step j, so the dashed diagonal compares each step with itself. The figure's own annotation "very low when (i, j) are far apart" corresponds to roughly 0.84–0.90 on the colour bar. So "low" here is still high in absolute terms. `[sourced: Fig. 3, approximate reading]`

**Figure 2 (p.4), in words.** Schematic. Panel (a) shows PrefixCache: the prompt and finished blocks are "cached", the current block is "decode", the rest are "MASK". Panel (b) shows DualCache: the suffix blocks are also marked as cached. The colour key separates prompt, cached, MASK, decoded, compute-cache and decode-token positions.

![Figure 2: block-wise KV cache, (a) PrefixCache and (b) DualCache](figures/fig2-kv-cache-blockwise.png)

*Figure 2 from Wu et al. 2025, arXiv 2505.22618, CC BY-NC-ND 4.0. Reproduced for private team study only (license does not allow redistribution). Cropped from the PDF, content unchanged.*

How to read it: time runs from t = 1 (top, everything after the prompt is MASK) to t = 0 (bottom, everything decoded). Pink arrows are "compute cache" and green arrows are "decode token". In (b) the suffix (Block 1) is already blue (cached) while Block 0 is being decoded. In (a) it stays grey (MASK) until its own turn. `[sourced: Fig. 2]`

### 4.2 The threshold rule (§3.3, Alg. 1 lines 7–9)

At each step, for every masked position `i` in the current block, compute `c^i`. **Unmask all positions with `c^i ≥ τ`. If none passes, unmask the single most confident position** (so the decoder always makes progress). `[sourced: §3.3; Alg. 1 lines 7–9]` The default is τ = 0.9. The paper explores 0.5 to 1.0 `[sourced: §4.1]`.

Note: the text of §3.3 says "exceeding a threshold", while Alg. 1 uses `≥`. This matters only for a confidence exactly equal to τ.

**Worked example (my numbers), τ = 0.9, a block of six masked positions:**

| Position | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Confidence | 0.97 | 0.93 | 0.85 | 0.40 | 0.91 | 0.12 |
| Passes 0.9? | yes | yes | no | no | yes | no |

Step result: positions 1, 2 and 5 are revealed together, which is three tokens in one forward pass. Position 3 (0.85) waits for a later step.

If all six confidences were below 0.9, for example [0.85, 0.40, 0.60, 0.30, 0.20, 0.12], the rule reveals only the most confident (position 1, at 0.85). That is the progress guarantee.

The number of tokens revealed per step is therefore data-dependent. The paper reports only the average: 3.25 tokens per step at τ = 0.9 on GSM8K (Fig. 5a) `[sourced: Fig. 5a]`.

### 4.3 Theorem 1: what it says and what each assumption means (§3.3, p.5–6; App. A, p.12–14)

**The statement, in plain words.** Suppose there is one specific target sequence `x* = (x_{i_1}, …, x_{i_n})` such that, for each position, the model's marginal probability of its target token is greater than `1 − ε`. Then:

1. **Equivalence for greedy decoding.** If `(n+1)ε ≤ 1`, the most likely joint sequence under the model is `x*`, and so is the most likely product-of-marginals sequence. So decoding the n positions in parallel gives the same answer as decoding them one by one (in the greedy sense). The paper says the bound is tight: if `ε > 1/(n+1)`, there exist distributions where the two argmaxes differ. `[sourced: Thm. 1, part 1]`
2. **Distance bounds.** The product distribution `q` is close to the joint `p`: `D_p(p,q) < ((n−1)^p + 2n)^{1/p} ε`; for total variation, `D_TV(p,q) < (3n−1)/2 · ε`; and `D_KL(p‖q) < (n−1)(H_b(ε) + ε ln(|V|−1))`. `[sourced: Thm. 1, part 2]`

**What each assumption means.**

- **"A specific sequence x\*" exists.** There is a target answer for these positions, and it is the one we want the decoder to produce. The theorem is about this one sequence, not about the distribution of all possible answers, and not about text quality.
- **"High confidence in each x_{ij}: p_j > 1 − ε."** Each position, looked at alone, is confident. This is a per-position statement about the marginals. It says nothing about the joint.
- **"(n+1)ε ≤ 1."** This is a budget. At ε = 0.1 the budget allows n up to 9. At ε = 0.3 it allows n up to 2 (since 2.33 is not an integer). This is the part that limits how many tokens can be revealed together.
- **"`p` is a well-defined joint."** Remark 1 (App. A, p.14) says the theorem "relies on" the model defining one coherent joint distribution, and that "while MDM may not strictly satisfy this property, its behavior typically offers a close approximation. The theorem holds for an idealized `p_θ`." Real MDMs may fail this, and the approximate cache changes the model's probabilities, so the assumption is not checked by the experiments.
- **Worst case.** Remark 1 also says the bounds "are derived from a worst-case analysis", and that "the actual case might be 'better behaved' than the worst-case scenario". `[sourced: App. A, Remark 1]`
- **Greedy decoding.** The theorem is about argmax (the single most likely sequence). It does not cover sampling. The paper never states the sampling temperature used in its experiments `[sourced: text search: no "temperature"]`.

**Worked example: the bound is tight (my calculation from the paper's construction, App. A Step 3).** Take n = 2 and vocabulary `{0, 1}`. Let the target be `x* = (0, 0)`. Take ε = 0.4, which is above 1/3. Set η = (1/3)(0.4 − 1/3) = 0.02222. Then:

- p(x*) = 1/3 − η = 0.3111
- p(1,0) = p(0,1) = 1/3 + η/2 = 0.3444

Checks: the three probabilities sum to 1. Each marginal of 0 is 0.6556, which is above 1 − 0.4 = 0.6, so the high-confidence assumption holds.

- Joint argmax: (1,0) or (0,1), with probability 0.3444. Not `x*`.
- Product: q(0,0) = 0.6556² = 0.4298, which is the largest. Argmax = `x*`.

So the two argmaxes disagree at ε = 0.4, and the bound `(n+1)ε ≤ 1` cannot be relaxed in general. `[hypothesis: my calculation of the paper's construction]`

**What the bound means for the threshold rule (my derivation, not in the paper).** When a position is revealed under the threshold rule, its marginal is at least `τ`, so `ε = 1 − τ` works for every revealed position. The condition `(n+1)(1−τ) ≤ 1` then gives `n ≤ 1/(1−τ) − 1`:

| τ | 0.5 | 0.7 | 0.8 | 0.9 | 0.95 |
|---|---|---|---|---|---|
| Largest n covered | 1 | 2 | 4 | 9 | 19 |

`[hypothesis: my derivation]`

Two consequences:

1. **The threshold rule does not enforce this cap.** Nothing stops more than `n` positions from passing the threshold in one step. If that happens, the theorem says nothing about the step. It does not say the step is wrong. The paper reports only the average number of tokens per step, 3.25 at τ = 0.9 (Fig. 5a). It does not report the distribution or the maximum.
2. **The factor rule does enforce the cap, with f = 1** (§4.4).

**Part 2 is loose for large n (my calculation from the paper's formula).** The TV bound is `(3n−1)/2 · ε`. At ε = 0.1 (τ = 0.9) this reaches 1.0 at n = 7, and TV can never exceed 1, so the bound is empty for n ≥ 7 `[hypothesis: my calculation]`. So at the default threshold, the quantitative part of the theorem gives no information for the larger blocks the rule can produce.

### 4.4 The factor rule (§3.3, p.6; Alg. 1 lines 10–13; App. C.2)

Sort the masked positions' confidences in descending order: `c_(1) ≥ c_(2) ≥ …`. Find the largest n such that

`(n+1)(1 − c_(n)) < f`

and unmask the top n positions, always including the most confident one. `f` is a fixed "decoding factor" hyperparameter `[sourced: §3.3; Alg. 1 lines 11–13]`. The paper says this "mirrors the bound in Theorem 1" `[sourced: §3.3]`.

**How to read it.** As n grows, `(n+1)` grows, and `(1 − c_(n))` also grows, because the sorted confidences fall. So the left side increases with n. The set of n that satisfy the inequality is therefore a prefix `{1, …, n*}`, and "largest n" is the last n before the first failure `[hypothesis: my derivation; the paper does not discuss this]`.

**The meaning of f.** The threshold bound uses one `ε` for every revealed position. The factor rule can use the least confident revealed position's `1 − c_(n)` as that `ε`, which gives exactly `(n+1)ε ≤ f`. So `f = 1` is the theorem's condition, and `f > 1` accepts more parallelism than the worst-case bound allows `[hypothesis: my reading]`. Fig. 8 marks factor 1.0 as "Selected" (approximate reading of the axis). The text does not state the value used in Table 11.

**Worked example (my numbers).** Six masked positions, sorted confidences `[0.99, 0.97, 0.80, 0.60, 0.40]` (five values shown; the list continues below 0.40 but the check stops at n = 5):

| n | (n+1)(1 − c_(n)) | < f = 0.5? | < f = 1? | < f = 2.5? |
|---|---|---|---|---|
| 1 | 2 × 0.01 = 0.02 | yes | yes | yes |
| 2 | 3 × 0.03 = 0.09 | yes | yes | yes |
| 3 | 4 × 0.20 = 0.80 | no | yes | yes |
| 4 | 5 × 0.40 = 2.00 | no | no | yes |
| 5 | 6 × 0.60 = 3.60 | no | no | no |

Results: f = 0.5 reveals 2 tokens; f = 1 reveals 3; f = 2.5 reveals 4. A larger f means more parallelism. `[hypothesis: my calculation]`

**The paper's claim about it.** "Compared to the threshold strategy, factor decoding achieves similar accuracy but significantly higher throughput" (§4.3). The numbers are in §5.9.

### 4.5 Algorithm 1, step by step (p.6)

```
Require: p_θ, prompt p0, answer length L, blocks K, block size B, steps per block T,
         threshold τ, use_DualCache, strategy ∈ {threshold, factor}, factor f
 1: x ← [p0; [MASK], ..., [MASK]]
 2: Initialize KV cache (single or dual) for x (fused with decoding)   // KV Cache Init
 3: for k = 1 to K do                              // blocks
 4:   s ← |p0| + (k−1)B,  e ← |p0| + kB
 5:   for t = 1 to T do                            // steps per block
 6:     Use cache, run p_θ on x^{[s,e)} if use_DualCache else x^{[s,:)}   // Cache reuse
 7:     For masked x^i, compute confidence c^i = max_x p_θ(x^i | ·)        // Confidence
 8:     if strategy == threshold then
 9:       Unmask all i in [s,e) with c^i ≥ τ, always unmask max c^i
10:     else if strategy == factor then
11:       Sort c^i descending as (c^(1), ..., c^(m))
12:       Find largest n such that (n+1)(1 − c^(n)) < f
13:       Unmask top-n tokens, always unmask the max c^i
14:     end if
15:     if all x^{[s,e)} unmasked then break
16:   end for
17:   ...
19:   Update KV cache: if use_DualCache: prefix & suffix; else: prefix   // Cache update
20: end for
21: return x
```

(Lines 15–17 are reproduced in simplified form; the layout is from the rendered page.) `[sourced: Alg. 1, p.6]`

Points to notice:

- **K means the number of blocks** in Alg. 1 (line 3). Appendix C uses **K for the total number of sampling steps** (Fig. 5 and Tables 3, 11 and so on). The same letter has two meanings in one paper.
- The inner loop runs at most `T` steps per block. If a block is still masked after T steps, the algorithm does not say what happens. It goes on to the cache update. Whether the official code ever hits this cap is a question for §8.
- Refresh happens once per block, at line 19.
- The threshold and the cache are independent components. The cache changes how the model is run; the threshold changes which positions are kept. Their combination is the "+Cache+Parallel" column of the tables.

---

## 5. Experiments and results, section by section

### 5.1 Setup (§4.1)

- Hardware: A100 80GB `[sourced: §4.1]`.
- Default: PrefixCache, block size 32, τ = 0.9. "Unless otherwise specified" `[sourced: §4.1]`. The Tables 1 and 2 cache mode for the "+Cache" columns is not stated. The default is probably PrefixCache `[hypothesis]`.
- Block size explored: "between 4 and 32" in the text (§4.1), but Fig. 4 goes up to 256 (§8).
- Threshold explored: 0.5 to 1.0 `[sourced: §4.1]`.
- Measured with lm-eval; speed is tokens per second to EOS.

### 5.2 Figure 1 (p.2): where the 27.6× comes from

Figure 1 has three panels. `[sourced: Fig. 1 caption, p.2]`

![Figure 1: Effectiveness of the components of Fast-dLLM (a: accuracy vs throughput, b: throughput and tokens per step, c: end-to-end speedup)](figures/fig1-speedup-breakdown.png)

*Figure 1 from Wu et al. 2025, arXiv 2505.22618, CC BY-NC-ND 4.0. Reproduced for private team study only (license does not allow redistribution). Cropped from the PDF, content unchanged.*

Panel (c) also prints the GSM8K 8-shot accuracy at generation length 1024: 77.3 for vanilla LLaDA and 76.0 for DualCache (the same as Table 4). `[sourced: Fig. 1(c)]`

- **(a)** GSM8K 5-shot accuracy (vertical) against throughput (horizontal), generation length 256. Points: LLaDA (about 79% accuracy, about 7 tokens/s), LLaDA+KVCache, LLaDA+Parallel, LLaDA+KVCache+Parallel (about 79% and about 54 tokens/s), Dream and its variants, LLaMA-3-8B (about 78% and about 37 tokens/s, approximate reading) and Qwen2.5-7B (about 83–84% and about 40 tokens/s, approximate reading). The arrows are labelled 8.1× (LLaDA) and 5.3× (Dream). `[sourced: Fig. 1(a), approximate reading for the unlabelled points]` The caption says the combination "provides up to an 8.1× increase in throughput with negligible accuracy reduction."
- **(b)** Bars are throughput and the line is tokens per step, for GSM8K 5-shot, generation length 256. Printed values:

| Config | Tokens per step | Throughput (tok/s) | Speedup vs LLaDA (Table 1) |
|---|---|---|---|
| LLaDA | 1.00 | 6.70 | 1× |
| +KVCache | 1.00 | 21.20 | 3.2× |
| +Parallel | 3.25 | 16.50 | 2.5× |
| +KVCache+Parallel | 3.01 | 54.40 | 8.1× |

- **(c)** Latency per step and per sample, for GSM8K 8-shot, generation length 1024, A100. Printed values:

| Config | Steps (printed "~") | Latency per step | Latency per sample | Throughput | Speedup as printed |
|---|---|---|---|---|---|
| LLaDA (vanilla) | 1024 | 0.26 s | 266 s | 0.7 tok/s | 1× |
| +Parallel | ~100 | 0.26 s | 26 s | 9.3 tok/s | 13.3× |
| +PrefixCache | ~140 | 0.14 s | 20 s | 13.0 tok/s | 1.4× |
| +DualCache | ~140 | 0.09 s | 12 s | 19.3 tok/s | 2.1× (27.6× vs vanilla) |

Check: 13.0/9.3 = 1.40 and 19.3/9.3 = 2.08, so the 1.4× and 2.1× are relative to +Parallel, not to the row above. `[hypothesis: my calculation]`

**Separating the two speedups (my arithmetic on the printed values; the paper does not do this).**

- **The cache alone** (Fig. 1b): 21.20/6.70 = 3.2×, with tokens per step unchanged at 1.00. So the cache's gain is entirely a lower cost per forward pass. Fig. 1(c) shows the same effect at longer generation: the per-step latency falls from 0.26 s to 0.14 s (PrefixCache) and 0.09 s (DualCache). `[hypothesis: my calculation]`
- **Parallel decoding alone** (Fig. 1b): 16.50/6.70 = 2.5×, with 3.25 tokens per step. The number of steps falls by about 3.25×, yet throughput rises only 2.5×. So the cost per step rises by about 1.3× (3.25/2.46 = 1.32). `[hypothesis: my calculation]` Fig. 1(c) instead shows the same 0.26 s per step for vanilla and +Parallel. The two figures use different settings (5-shot/256 against 8-shot/1024), so the difference may be real or may come from how the step cost is defined. The paper does not explain it.
- **Both together** (Fig. 1b): 54.40/6.70 = 8.1×. The product of the two separate speedups is 3.2 × 2.5 = 8.0, so in this one cell the gains multiply. Across the 16 cells of Tables 1 and 2, they do not always do so (§5.3).
- **The step count rises with the cache** in Fig. 1(c) (about 100 steps for +Parallel, about 140 for +PrefixCache and +DualCache). The paper does not explain why. A plausible reason is that the approximate cache changes the logits, so a different number of tokens pass the threshold at each step. `[hypothesis]`

**The 27.6× headline is a tokens-per-second ratio.** From the printed values, the latency ratio is 266 s / 12 s = 22.2× (`[hypothesis: my calculation]`). The rest of the 27.6× comes from producing more output per second: 0.7 tok/s × 266 s ≈ 186 output tokens for vanilla, and 19.3 tok/s × 12 s ≈ 232 for DualCache. The value 0.7 is rounded, so the true counts could differ by about ten percent. `[hypothesis: my calculation from rounded printed values]`

### 5.3 Tables 1 and 2: main results (§4.2)

**Table 1 (LLaDA-Instruct), reproduced.** `[sourced: Table 1, p.7]` Each cell is accuracy, then throughput (tokens/s) with speedup relative to the LLaDA baseline in brackets.

| Benchmark | Gen length | LLaDA | +Cache | +Parallel | +Cache+Parallel (Fast-dLLM) |
|---|---|---|---|---|---|
| GSM8K (5-shot) | 256 | 79.3 / 6.7 (1×) | 79.5 / 21.2 (3.2×) | 79.2 / 16.5 (2.5×) | 78.5 / 54.4 (8.1×) |
| | 512 | 77.5 / 3.2 (1×) | 77.0 / 10.4 (3.3×) | 77.6 / 18.6 (5.8×) | 77.2 / 35.3 (11.0×) |
| MATH (4-shot) | 256 | 33.5 / 9.1 (1×) | 33.3 / 23.7 (2.6×) | 33.4 / 24.8 (2.7×) | 33.2 / 51.7 (5.7×) |
| | 512 | 37.2 / 8.0 (1×) | 36.2 / 19.7 (2.5×) | 36.8 / 23.8 (3.0×) | 36.0 / 47.1 (5.9×) |
| HumanEval (0-shot) | 256 | 41.5 / 30.5 (1×) | 42.7 / 40.7 (1.3×) | 43.9 / 101.5 (3.3×) | 43.3 / 114.1 (3.7×) |
| | 512 | 43.9 / 18.4 (1×) | 45.7 / 29.3 (1.6×) | 43.3 / 57.1 (3.1×) | 44.5 / 73.7 (4.0×) |
| MBPP (3-shot) | 256 | 29.4 / 6.0 (1×) | 29.6 / 17.0 (2.8×) | 28.4 / 24.8 (4.1×) | 28.2 / 44.8 (7.5×) |
| | 512 | 14.8 / 4.3 (1×) | 13.4 / 10.1 (2.3×) | 15.0 / 22.3 (5.1×) | 13.8 / 39.5 (9.2×) |

**Table 2 (Dream-Base), reproduced.** `[sourced: Table 2, p.8]`

| Benchmark | Gen length | Dream | +Cache | +Parallel | +Cache+Parallel (Fast-dLLM) |
|---|---|---|---|---|---|
| GSM8K (5-shot) | 256 | 75.0 / 9.1 (1×) | 74.3 / 32.5 (3.6×) | 74.2 / 14.2 (1.6×) | 74.8 / 48.2 (5.3×) |
| | 512 | 76.0 / 7.7 (1×) | 74.3 / 25.6 (3.3×) | 73.4 / 14.6 (1.9×) | 74.0 / 42.9 (5.6×) |
| MATH (4-shot) | 256 | 38.4 / 11.4 (1×) | 36.8 / 34.3 (3.0×) | 37.9 / 27.3 (2.4×) | 37.6 / 66.8 (5.9×) |
| | 512 | 39.8 / 9.6 (1×) | 38.0 / 26.8 (2.8×) | 39.5 / 31.6 (3.2×) | 39.3 / 63.3 (6.5×) |
| HumanEval (0-shot) | 256 | 49.4 / 23.3 (1×) | 53.7 / 35.2 (1.5×) | 49.4 / 45.6 (2.0×) | 54.3 / 62.0 (2.8×) |
| | 512 | 54.3 / 16.3 (1×) | 54.9 / 27.8 (1.7×) | 51.8 / 29.8 (1.8×) | 54.3 / 52.8 (3.2×) |
| MBPP (3-shot) | 256 | 56.6 / 11.2 (1×) | 53.2 / 34.5 (3.1×) | 53.8 / 31.8 (2.8×) | 56.4 / 76.0 (6.8×) |
| | 512 | 55.6 / 9.4 (1×) | 53.8 / 26.7 (2.8×) | 55.4 / 37.6 (4.0×) | 55.2 / 73.6 (7.8×) |

**What the tables show.**

- The cache alone gives 1.3–3.6×, and the parallel rule alone gives 1.6–5.8×. Both are measured against the same baseline.
- The combination gives 3.7–11.0× for LLaDA and 2.8–7.8× for Dream.
- Accuracy stays close to the baseline in these two tables. In the Fast-dLLM column of Table 1 the largest drops are 1.2 points (MATH 512: 37.2 to 36.0; MBPP 256: 29.4 to 28.2). Across all Table 1 columns the largest is 1.4 (MBPP 512 +Cache: 14.8 to 13.4). The largest gain is 4.9 points on Dream HumanEval 256 (49.4 to 54.3, which is the paper's "+Cache+Parallel" column against the baseline) `[sourced: Tables 1–2; my calculation]`.
- **Multiplicative or not?** For each cell, the table below divides the combined speedup by the product of the two separate speedups. A ratio of 1 means the gains multiply. `[hypothesis: my calculation from the printed speedups, rounded to 0.1×]`

| Model, benchmark, gen | Cache × | Parallel × | Both × | Product | Both ÷ product |
|---|---|---|---|---|---|
| LLaDA GSM8K 256 | 3.2 | 2.5 | 8.1 | 8.0 | 1.01 |
| LLaDA GSM8K 512 | 3.3 | 5.8 | 11.0 | 19.1 | 0.57 |
| LLaDA MATH 256 | 2.6 | 2.7 | 5.7 | 7.0 | 0.81 |
| LLaDA MATH 512 | 2.5 | 3.0 | 5.9 | 7.5 | 0.79 |
| LLaDA HumanEval 256 | 1.3 | 3.3 | 3.7 | 4.3 | 0.86 |
| LLaDA HumanEval 512 | 1.6 | 3.1 | 4.0 | 5.0 | 0.81 |
| LLaDA MBPP 256 | 2.8 | 4.1 | 7.5 | 11.5 | 0.65 |
| LLaDA MBPP 512 | 2.3 | 5.1 | 9.2 | 11.7 | 0.78 |
| Dream GSM8K 256 | 3.6 | 1.6 | 5.3 | 5.8 | 0.92 |
| Dream GSM8K 512 | 3.3 | 1.9 | 5.6 | 6.3 | 0.89 |
| Dream MATH 256 | 3.0 | 2.4 | 5.9 | 7.2 | 0.82 |
| Dream MATH 512 | 2.8 | 3.2 | 6.5 | 9.0 | 0.73 |
| Dream HumanEval 256 | 1.5 | 2.0 | 2.8 | 3.0 | 0.93 |
| Dream HumanEval 512 | 1.7 | 1.8 | 3.2 | 3.1 | 1.05 |
| Dream MBPP 256 | 3.1 | 2.8 | 6.8 | 8.7 | 0.78 |
| Dream MBPP 512 | 2.8 | 4.0 | 7.8 | 11.2 | 0.70 |

Reading: the ratio ranges from 0.57 to 1.05. Only 4 of the 16 cells are within about 8% of the product (ratios 1.01, 0.92, 0.93, 1.05). The other 12 fall short of it by 11% to 43% (ratios 0.57 to 0.89). So the gains are usually sub-multiplicative, not multiplicative. The clearest case is LLaDA GSM8K 512: the cache alone gives 3.3× and parallel alone 5.8×, but together they give 11.0× rather than about 19×. The paper does not explain the shortfall. `[hypothesis]`

**The claim "often pushing speedups to 4×–6×" (§4.2)** applies to only four of the sixteen parallel-only cells: LLaDA GSM8K 512 (5.8×), LLaDA MBPP 256 (4.1×), LLaDA MBPP 512 (5.1×) and Dream MBPP 512 (4.0×). The rest are between 1.6× and 3.3× `[hypothesis: my count from Tables 1–2]`.

**The "within 1–2 points" claim (§4.2)** holds for the combined Fast-dLLM column of Tables 1 and 2 (largest drops: 1.2 in Table 1; 2.0 in Table 2, Dream GSM8K 512, 76.0 to 74.0). It does not hold for every column. In Table 2 the single-component columns lose up to 3.4 points (Dream MBPP 256 +Cache, 56.6 to 53.2; +Parallel: 2.8 on MBPP 256, 2.6 on GSM8K 512, 2.5 on HumanEval 512). In Table 1, +Cache loses 1.4 on MBPP 512. It also does not hold in Table 5 (§5.7), where caching drops accuracy by 3.5–4.1 points at generation length 512. `[sourced: Tables 1, 2, 5; my calculation]`

### 5.4 Figure 4: cache block size (§4.3, p.7)

Figure 4 shows GSM8K 5-shot accuracy (blue, left axis, roughly 55–80) and throughput (orange, right axis, roughly 6–22 tokens/s) against cache block size, on a log-scaled horizontal axis from 4 to 256. A dashed "No cache" line sits near 6.7 tokens/s on the right axis and near 79% on the left, and a "3.3× Speedup" arrow runs from the no-cache throughput to block 32, which is marked "Selected". `[sourced: Fig. 4, p.7]`

![Figure 4: impact of cache block size on accuracy and throughput](figures/fig4-cache-block-size.png)

*Figure 4 from Wu et al. 2025, arXiv 2505.22618, CC BY-NC-ND 4.0. Reproduced for private team study only (license does not allow redistribution). Cropped from the PDF, content unchanged.*

Approximate readings: accuracy is about 79.5 at block 4, about 80 at block 8, about 78.5 at 16, about 79 at 32 (Selected), about 77.5 at 64, about 72 at 128 and about 53 at 256. Throughput rises from about 15 tokens/s at block 4 to about 18 at block 8 and about 21–22 from block 16 upward (about 22 at block 32, the Selected point). `[sourced: Fig. 4, approximate reading]`

**What it shows.** Small blocks keep accuracy high but add update overhead. Large blocks lower accuracy because "increased context mismatch". The paper says "Block size of 32 achieves the best trade-off" `[sourced: §4.3]`. `[hypothesis: the dashed line is the vanilla baseline (6.7 tokens/s in Table 1), so Fig. 4 is cache-only, without the parallel rule]`. The paper does not say how the block-256 point is defined.

### 5.5 Figure 5 and Figure 8: threshold against fixed tokens per step (§4.3, App. C.2)

**Figure 5 (p.8), in words.** Three panels, all on GSM8K 5-shot, for LLaDA. `[sourced: Fig. 5 caption]`

- **(a)** Accuracy against threshold (0.5 to 1.0) for the threshold rule, with the average tokens per step printed on each point. Dashed horizontal lines show a fixed-k baseline for k = 2, 4 and 8 tokens per step.
- **(b)** Inference steps against threshold.
- **(c)** Accuracy against average tokens per step: the threshold curve, the fixed-step points (2, 4, 8) and the one-token-per-step baseline.

![Figure 5: threshold rule vs fixed tokens per step on GSM8K 5-shot (a: accuracy vs threshold, b: steps vs threshold, c: accuracy vs tokens per step)](figures/fig5-threshold-vs-fixed-k.png)

*Figure 5 from Wu et al. 2025, arXiv 2505.22618, CC BY-NC-ND 4.0. Reproduced for private team study only (license does not allow redistribution). Cropped from the PDF, content unchanged.*

Printed tokens per step on the threshold curve: τ = 0.5: 7.01, 0.6: 6.17, 0.7: 5.12, 0.8: 4.24, 0.9: 3.25, 1.0: 1.00 `[sourced: Fig. 5(a), printed labels]`.

Approximate readings:

- Accuracy along the threshold curve, from τ = 0.5 to 1.0: about 66.5, 72, 76, 77.5, 79, 79.5. At τ = 0.5 (7.01 tokens per step) the accuracy is about the same as fixed k = 4 (4 tokens per step), so the threshold rule gets nearly twice the parallelism at that accuracy.
- Fixed-k lines: about 75 (k = 2), about 66 (k = 4), about 31 (k = 8). `[sourced: Fig. 5(a), approximate reading]`
- Steps: about 37, 41, 50, 60, 79 and 256. These fit `256 / average tokens per step` at every point (for example 256 / 3.25 = 79), which suggests the generation length is 256, although the caption does not say so. `[hypothesis: my check]`

**What it shows.** At about four tokens per step, the threshold rule (τ = 0.8, 4.24 tokens per step, about 77%) beats fixed k = 4 (about 66%) by roughly 11 points. The threshold rule at τ = 0.9 reveals more tokens per step than fixed k = 2 (3.25 against 2) and is also more accurate (about 79% against about 75%), so in Fig. 5(c) that point lies above and to the right of the k = 2 point. These readings are approximate; the paper states that the curve "consistently outperforms" the fixed baselines (§4.3) `[sourced: Fig. 5(c) caption]`.

**Figure 8 (p.19; App. C.2), factor against fixed k.** GSM8K 5-shot, for the factor rule with f from 0.7 to 1.9. `[sourced: Fig. 8 caption]` Printed tokens per step: 3.79, 4.41, 4.92, 5.26, 5.68. The Selected point is at factor 1.0, which is 4.41 tokens per step (approximate reading of the factor axis; the text does not give f). Approximate accuracies: about 78 at f = 0.7, about 77.5 at f = 1.0 (Selected), about 76 at 1.3, about 74.5 at 1.6, about 73.5 at 1.9. The Selected accuracy (about 77.5) equals the factor accuracy printed in Table 11 for GSM8K 256 (77.5), so Table 11 probably uses f = 1.0 `[hypothesis: matching numbers]`. Steps: about 68, 58, 52, 49, 45 (computed as 256 divided by tokens per step, which matches the readings). The dashed baselines are about 75 (k = 2), about 66 (k = 4) and about 79 (one token per step). `[sourced: Fig. 8, approximate reading; steps by my check]`

![Figure 8: factor rule vs fixed tokens per step on GSM8K 5-shot (a: accuracy vs factor, b: steps vs factor, c: accuracy vs tokens per step)](figures/fig8-factor-vs-fixed-k.png)

*Figure 8 from Wu et al. 2025, arXiv 2505.22618, CC BY-NC-ND 4.0. Reproduced for private team study only (license does not allow redistribution). Cropped from the PDF, content unchanged.*

### 5.6 LLaDA-V: block size and refresh (§4.2, App. C.1; Table 3, Tables 9–10)

**Table 3 (LLaDA-V, §4.2), reproduced.** `[sourced: Table 3, p.9]` "Full steps" is the baseline, "Half steps" halves the steps.

| Metric | MathVista Full | MathVista Half | MathVista Fast-dLLM | MathVerse Full | MathVerse Half | MathVerse Fast-dLLM |
|---|---|---|---|---|---|---|
| Accuracy (%) | 59.2 | 59.7 | 56.6 | 28.5 | 28.3 | 28.6 |
| Throughput (tok/s, speedup) | 2.84 (1×) | 5.56 (1.96×) | 28.2 (9.9×) | 2.75 (1×) | 5.17 (1.88×) | 23.3 (8.5×) |

**Table 9 (App. C.1), reproduced.** Effect of block length on MathVista, 48 steps. `[sourced: Table 9, p.16]`

| Block length | 4 | 8 | 16 | 32 | 96 |
|---|---|---|---|---|---|
| Accuracy (%) | 51.2 | 50.7 | 51.8 | 52.3 | 59.7 |
| Throughput (tok/s) | 6.1 | 6.2 | 5.5 | 5.5 | 5.6 |

**Table 10 (App. C.1), reproduced.** Effect of the refresh interval, block length 96. `[sourced: Table 10, p.17]`

| Refresh interval (steps) | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| Accuracy (%) | 59.2 | 59.2 | 58.2 | 57.1 | 56.6 |
| Throughput (tok/s) | 15.9 | 19.5 | 21.1 | 25.2 | 28.2 |

The Table 3 Fast-dLLM row matches the r = 32 row of Table 10 (56.6% and 28.2 tok/s). The text does not say which r Table 3 uses; this is an inference from the matching numbers `[hypothesis]`.

**What it shows.** LLaDA-V loses more than 8 points of accuracy with blocks of 4–8 compared with a single block of 96. So the authors use one large block and refresh the cache on a schedule instead. Refreshing every 32 steps costs about 2.6 points of accuracy against refreshing every 2 steps, and gives 1.8× the throughput. `[sourced: App. C.1; computed differences]`

**Caveat.** This is a 48-step setting on one multimodal benchmark, and the throughput numbers are low (5–28 tok/s). It does not show that the refresh schedule would work for the text model.

### 5.7 Tables 4 and 5: prompt length and generation length (§4.3)

**Table 4 (LLaDA, generation length 1024), reproduced.** `[sourced: Table 4, p.9]` The paper's header is "Parallel Decoding" over three columns; "No Cache" is the threshold rule without a KV cache.

| Setting | LLaDA | No Cache (parallel only) | PrefixCache | DualCache |
|---|---|---|---|---|
| 5-shot | 77.0 / 1.1 (1×) | 77.4 / 11.7 (10.6×) | 75.2 / 14.4 (13.1×) | 74.7 / 21.6 (19.6×) |
| 8-shot | 77.3 / 0.7 (1×) | 78.0 / 9.3 (13.3×) | 75.7 / 13.0 (18.6×) | 76.0 / 19.3 (27.6×) |

**Table 5 (LLaDA, 8-shot, generation length 256 to 1024), reproduced.** `[sourced: Table 5, p.9]`

| Gen length | LLaDA | No Cache (parallel only) | PrefixCache | DualCache |
|---|---|---|---|---|
| 256 | 77.6 / 4.9 (1×) | 77.9 / 16.4 (3.3×) | 77.3 / 49.2 (10.0×) | 76.9 / 46.3 (9.4×) |
| 512 | 78.9 / 2.3 (1×) | 78.9 / 14.0 (6.1×) | 74.8 / 32.0 (13.9×) | 75.4 / 36.4 (15.8×) |
| 1024 | 77.3 / 0.7 (1×) | 78.0 / 9.3 (13.3×) | 75.7 / 13.0 (18.6×) | 76.0 / 19.3 (27.6×) |

**What the tables show.**

- Speedup grows with prompt length (5-shot to 8-shot, DualCache 19.6× to 27.6× at 1024) and with generation length (DualCache 9.4× at 256, 15.8× at 512, 27.6× at 1024, 8-shot). The paper says the same `[sourced: §4.3]`.
- Accuracy falls when the cache is added to the parallel rule: at generation 512, from 78.9 (no cache) to 74.8 (PrefixCache) and 75.4 (DualCache). At generation 1024, from 78.0 to 75.7 and 76.0. So the cache costs about 2 to 4 points on this 8-shot setting `[sourced: Table 5; my calculation of the differences]`. This is more than the "within 1–2 points" stated in §4.2.
- At generation 256, PrefixCache is faster than DualCache (49.2 against 46.3). The text says DualCache "generally achieves higher speedup" `[sourced: §4.3]`. Both are true in this data; the exception is at the shortest length.

### 5.8 Table 12: LLaDA-1.5 (App. C.3)

`[sourced: Table 12, p.19]`. Accuracy, then throughput with speedup over the LLaDA baseline in brackets. The caption says the speedups are "relative to the LLaDA baseline". The printed numbers suggest vanilla LLaDA for both columns, not a LLaDA-1.5 baseline: 59.4/8.9 = 6.7, 33.0/10.3 = 3.2, 53.7/5.9 = 9.1 and 41.1/5.1 = 8.1 tok/s match the vanilla LLaDA throughputs of Table 1 (6.7, 3.2, 9.1, 8.0). So these speedups do not measure how much Fast-dLLM accelerates LLaDA-1.5 itself `[hypothesis: my calculation]`.

| Benchmark | Gen length | LLaDA (Fast-dLLM) | LLaDA-1.5 (Fast-dLLM) |
|---|---|---|---|
| GSM8K (5-shot) | 256 | 78.5 / 54.1 (8.1×) | 80.7 / 59.4 (8.9×) |
| | 512 | 77.2 / 35.3 (11.0×) | 80.4 / 33.0 (10.3×) |
| MATH (4-shot) | 256 | 33.2 / 51.7 (5.7×) | 32.6 / 53.7 (5.9×) |
| | 512 | 36.0 / 47.1 (5.9×) | 35.1 / 41.1 (5.1×) |

LLaDA-1.5 is more accurate on GSM8K (by 2.2 and 3.2 points, as the text says) and slightly faster on MATH 256, but slower on GSM8K 512 and MATH 512. The text says "LLaDA-1.5 consistently provides either superior accuracy or better decoding speed across settings" (App. C.3). That does not hold at MATH 512, where it is both less accurate (35.1 against 36.0) and slower (41.1 against 47.1). See §8.

### 5.9 Appendix C.2: factor against threshold (Table 11, Fig. 8)

**Table 11, reproduced.** Threshold against factor, GSM8K and MATH, Fast-dLLM (PrefixCache is assumed, and the factor value is not in the text). `[sourced: Table 11, p.17]`

| Benchmark | Gen length | Threshold: acc / tok/s (speedup) | Factor: acc / tok/s (speedup) |
|---|---|---|---|
| GSM8K (5-shot) | 256 | 78.5 / 54.4 (8.1×) | 77.5 / 78.5 (11.7×) |
| | 512 | 77.2 / 35.3 (11.0×) | 74.8 / 47.1 (14.7×) |
| MATH (4-shot) | 256 | 33.2 / 51.7 (5.7×) | 32.0 / 78.3 (8.6×) |
| | 512 | 36.0 / 47.1 (5.9×) | 35.2 / 64.6 (8.1×) |

**What it shows.** The threshold rule is marginally more accurate in all four settings (by 0.8 to 2.4 points). The factor rule is faster by a factor of 1.33 to 1.51 (in row order: GSM8K 256 1.44, GSM8K 512 1.33, MATH 256 1.51, MATH 512 1.37). The text says "1.4–1.5× higher throughput ... across all settings" and "40–50% higher" (App. C.2). Two of the four ratios are below 1.4, so the text overstates the range (see §8). `[sourced: Table 11; my calculation]`

**Figure 8 (p.19).** Described in §5.5. Its message is that the factor rule's accuracy-against-tokens-per-step curve is at or above the fixed-k baselines, and that accuracy falls only slowly as f grows from 0.7 to 1.9.

### 5.10 Appendix C.4: how many tokens are revealed per step (Fig. 7, p.18)

Figure 7 plots the average number of tokens revealed at each step (vertical, 0 to about 12) against step index (horizontal, 1 to about 100), with a 95% confidence interval across samples as a shaded band. `[sourced: Fig. 7 caption]`

![Figure 7: average number of tokens revealed per decoding step, with 95% confidence band](figures/fig7-tokens-per-step.png)

*Figure 7 from Wu et al. 2025, arXiv 2505.22618, CC BY-NC-ND 4.0. Reproduced for private team study only (license does not allow redistribution). Cropped from the PDF, content unchanged.*

Approximate readings: the mean is about 1.6 at step 1, jumps to about 4.3 at step 2, falls to about 3 at steps 4–5 and to a minimum of about 2.6 at steps 6–7. It then climbs to about 4 by step 17–20 and to 4.5–5.5 from about step 22. It stays roughly between 4 and 5.5 through about step 70, with local maxima of about 5.8 (step 32) and about 5.5–5.6 (steps 50–55), and no sharp peak. After about step 70 it oscillates between about 3 and 6 (spike of about 6.5 at step 97) and the confidence band widens, reaching about 12.5 at step 97. The mean ends at about 2 at steps 99–100. `[sourced: Fig. 7, approximate reading]`

The text says the mean "peak[s] roughly between step 30 to step 60" and that "tail-end decoding steps" are more variable (App. C.4). The figure shows a plateau more than a peak. The caption does not give the benchmark, generation length or factor used. So the figure cannot be tied to a row of any table. `[hypothesis]`

### 5.11 Appendix C.5: LLaMA comparison (Fig. 9, p.20)

Figure 9 plots throughput (tokens/s, vertical, 0 to about 650) against batch size (horizontal, 1 to 32) for three methods: PrefixCache, LLaDA (vanilla) and LLaMA (AR). Generation lengths are 16, 32 and 64. Prefill is 256. Hardware is A100. `[sourced: App. C.5, Fig. 9]`

![Figure 9: throughput vs batch size for PrefixCache, LLaDA and LLaMA (AR) at generation lengths 16, 32, 64](figures/fig9-batch-throughput.png)

*Figure 9 from Wu et al. 2025, arXiv 2505.22618, CC BY-NC-ND 4.0. Reproduced for private team study only (license does not allow redistribution). Cropped from the PDF, content unchanged.*

Printed values in the text: at generation 16 and batch 32, PrefixCache reaches "over 211 tokens/s" and vanilla LLaDA reaches "only 43 tokens/s", which the paper calls "nearly 5×" `[sourced: App. C.5]`. Approximate readings at batch 32: LLaMA about 435 (length 16), about 560 (length 32) and about 650 (length 64). PrefixCache about 211, about 177 and about 140 (the same order of lengths). Vanilla LLaDA is nearly flat at about 40 across all lengths. At batch 1, all curves start near 25–30 tokens/s `[sourced: Fig. 9, approximate reading]`.

**The paper's reading.** LLaDA "plateaus after batch size 8", because a dLLM is "compute-bound by nature". LLaMA "benefits greatly from large batch sizes" and moves from memory-bound to compute-bound `[sourced: App. C.5]`. The conclusion: PrefixCache "bridge[s] the gap" at small batch and short generations, but at batch 32 the gap depends on the generation length: PrefixCache is about half of LLaMA at length 16 (about 211 against about 435), about a third at length 32 (about 177 against about 560) and about a fifth at length 64 (about 140 against about 650). §4.3 says that at small batch sizes PrefixCache is "comparable to or even exceeding" the AR model, and that as the batch grows "PrefixCache struggles to match LLaMA" `[sourced: §4.3 and App. C.5; my calculation of the ratio from approximate readings]`.

**Caveats, all from the paper's own setup.**

1. **Cache only.** "parallel decoding allows multiple tokens to be generated simultaneously affected by dummy input tokens. To ensure fairness, we focus solely on the acceleration provided by caching techniques" `[sourced: App. C.5]`. So Fig. 9 says nothing about the parallel rule.
2. **Short generations.** 16, 32 and 64 tokens. The main tables use 256 and 512 (Tables 1–2), and the 1024 setting is in Tables 4–5.
3. **Prefill fixed at 256.** The 2k prompts in §4.3 are not tested here.
4. **The LLaMA model is not named** in App. C.5. Fig. 1(a) names LLaMA-3-8B `[sourced: Fig. 1(a)]`. It is probably the same model, but that is not stated `[hypothesis]`.
5. **Different hardware or software from ours.** The paper does not say what inference engine ran either model, so the comparison cannot be reproduced exactly from the text.

### 5.12 Appendices A and B: proof and case studies

**Appendix A (proof, p.12–14).** Four steps: (1) show that `x*` is the unique maximizer of `q` when `(n+1)ε ≤ 1`; (2) show that it is also the maximizer of `p`, using a Bonferroni inequality `P(∩ A_j) ≥ 1 − Σ P(A_j^c)`; (3) show the bound is tight, with the two-value construction used in §4.3; (4) bound the distances, with the KL divergence written as a conditional total correlation of the revealed positions `I(X_{i_1}; …; X_{i_n} | E)`, then bounded by a sum of conditional entropies. Step 2 reads "(n+1)ε < 1", while the theorem states "≤" (see §8). `[sourced: App. A]`

**Appendix B (case studies, p.15–16).** Qualitative, one arithmetic prompt ("A robe takes 2 bolts of blue fiber and half that much white fiber..."). Table 6 shows that PrefixCache and DualCache give answers that are correct and similar to the original. Table 7 shows the same for DualCache with block sizes 8, 16 and 32. Table 8 shows the threshold at 0.7, 0.8 and 0.9, with NFE (forward passes) of 9, 12 and 20: the answer is the same, and the cost rises with the threshold `[sourced: Tables 6–8]`. Figure 6 (p.16) compares LLaDA-V with and without Fast-dLLM on an image caption: 63.0 s against 6.8 s, and the caption is judged comparable `[sourced: Fig. 6 caption]`. These are single examples and are not evidence about quality on a benchmark.

---

## 6. The paper's conclusions

`[sourced: abstract; §1; §4.2; §4.3; App. C.2; App. C.5]`

1. The block-wise approximate cache and the confidence-aware parallel rule together give up to 27.6× throughput on LLaDA (Table 4, 8-shot, length 1024), with "minimal accuracy loss".
2. On the GSM8K main setting, the combined method gives 8.1× at generation 256 and 11.0× at 512 (Table 1).
3. The threshold rule beats fixed-k decoding at matched tokens per step (Fig. 5), and the factor rule gives similar accuracy with higher throughput than the threshold (Table 11).
4. PrefixCache makes LLaDA competitive with an AR model at small batch and short generations, but LLaMA scales better with batch (Fig. 9, short generations, cache only).
5. The methods generalize across LLaDA, LLaDA-1.5, Dream, and LLaDA-V, across tasks (math, code) and modalities (text, vision) `[sourced: §4.2, p.9]`.

---

## 7. Limitations: stated by the paper, and our observations

### 7.1 Stated by the paper

- **Block size trade-off.** Small blocks maximize accuracy but add cache-update overhead; large blocks lose accuracy through "context mismatch" (§4.3).
- **Block sensitivity in LLaDA-V.** Accuracy drops by more than 8 points with blocks of 8 or fewer, so refresh-based updates are used instead (§4.2, App. C.1).
- **The cache error is approximate.** "This approach results in an approximate decoding process" (§3.2).
- **The theorem is a worst-case bound**, and it assumes an idealized joint distribution (App. A, Remark 1).
- **Dummy tokens in batched experiments.** In App. C.5 the parallel rule is excluded to keep the comparison fair.
- **Later steps are more variable** (App. C.4).
- **Diffusion models are more expensive per step.** "This reflects a general challenge for diffusion-based LLMs, which tend to incur higher computational overhead due to full attention operations during decoding" (§4.3).

### 7.2 Our observations (not stated by the paper, or only partly)

- **No seeds, repeats or variance on the main tables.** Only the Fig. 7 band is a confidence interval, and it is across samples in one run. We cannot tell whether a 1–2 point difference in Tables 1 and 2 is noise.
- **Tokens per second depends on output length.** Table 4 and Fig. 1(c) show that the vanilla and accelerated runs produce different numbers of output tokens. The speedup in tokens per second therefore mixes time with length (§5.2).
- **The step count is not reported for the main tables.** Forward passes appear only in Fig. 5(b), Fig. 1(c) (approximately) and Table 8. We cannot compare NFE across Tables 1, 2 and 4 directly.
- **One hardware type, and no engine details.** A100 only. The paper does not say whether the attention is SDPA, flash, or something else, or how the model was loaded.
- **English only.** The benchmarks are English math and code. There is no Spanish, no multilingual benchmark, and no measurement of sub-word pieces (grep: no "Spanish" or "multilingual").
- **The comparison is against fixed-k decoding only** (Figs. 5 and 8, on GSM8K 5-shot). There is no comparison with other adaptive planners. The paper cites auxiliary-model alternatives [16, 34] and does not compare with them.
- **No analysis of which positions are co-revealed.** The paper never measures whether co-revealed positions are adjacent, from the same word, or dependent. Its theory concerns dependence between co-revealed positions, but the experiments do not look at it. This is the gap H-001 would fill.
- **The threshold is run on one model at a time, and the parallelism it produces varies a lot between models.** See §9 (our H-001 smoke with Fast-dLLM v2 gave 1.15 tokens per step at τ = 0.9, while Fig. 5 reports 3.25 for LLaDA).
- **The LLaMA comparison** is cache-only, has short generations, and does not name the model (§5.11).
- **The qualitative examples (Tables 6–8, Fig. 6) use one prompt each.**

---

## 8. Discrepancies and open questions

Each item states what the paper says and what we found. None is resolved.

1. **The 27.6× headline is a tokens-per-second ratio, not a latency ratio.** Fig. 1(c) prints 266 s against 12 s, which is 22.2×. The rest comes from more output tokens per second (about 186 against about 232 by our arithmetic on rounded values) `[hypothesis: my calculation]`.
2. **"Within 1–2 points" (§4.2) against Table 5.** At generation 512 the cache lowers accuracy by 3.5 to 4.1 points compared with the no-cache parallel rule and by 3.5 to 4.1 points compared with LLaDA (78.9 against 74.8 and 75.4). At generation 1024 the drop from the no-cache parallel rule is 2.0 to 2.3 points `[sourced: Table 5; my calculation]`.
3. **"1.4–1.5× higher throughput" (App. C.2) against Table 11.** The printed ratios are 1.44, 1.51, 1.33 and 1.37. The text's "40–50% higher" should read roughly "33–51%" `[my calculation]`.
4. **"LLaDA-1.5 consistently provides either superior accuracy or better decoding speed" (App. C.3) against Table 12.** At MATH 512 LLaDA-1.5 is both less accurate (35.1 against 36.0) and slower (41.1 against 47.1). The text acknowledges the MATH 512 slowdown but not the accuracy drop.
5. **LLaDA GSM8K 256 throughput: 54.4 (Table 1, Table 11) against 54.1 (Table 12, App. C.3 text).** The accuracy agrees at 78.5.
6. **Threshold comparison: "exceeding" (§3.3) against "≥" (Alg. 1 line 9).** Matters only for ties at exactly τ.
7. **The theorem's condition: "≤" (statement) against "< 1" (proof, App. A p.12).** The proof says "(n+1)ε < 1 ... exactly this condition". The factor rule uses "<" throughout.
8. **Block size: "between 4 and 32" (§4.1) against Fig. 4 and §4.3, which go up to 256.**
9. **The letter K means two things.** In Alg. 1, K is the number of blocks. In Appendix C it is the total number of sampling steps (Fig. 5, Tables 3 and 11, App. C.2). Read the appendix with that in mind.
10. **Fig. 1(b) against Fig. 1(c) on the per-step cost of parallel decoding.** Fig. 1(b) implies that a parallel step costs about 1.3× a vanilla step; Fig. 1(c) shows the same 0.26 s. The settings differ, so this may not be a contradiction. The paper does not reconcile them `[hypothesis: my calculation]`.
11. **Why the step count rises with the cache (Fig. 1(c): about 100 against about 140).** Not explained. A plausible reason is that the approximate cache changes the logits and so the number of tokens passing the threshold `[hypothesis]`.
12. **Fig. 4's "No cache" line.** It sits at 6.7 tokens/s, which is the vanilla LLaDA throughput in Table 1, so the curves are probably cache-only. The caption does not say so `[hypothesis]`.
13. **The cache mode behind the "+Cache" columns of Tables 1 and 2 is not stated.** The default in §4.1 is PrefixCache. `[unknown]`
14. **Generation length for Fig. 5 is not stated.** The steps readings fit 256 (§5.5) `[hypothesis]`.
15. **The factor value for Table 11 is not in the text.** Fig. 8 marks factor 1.0 as Selected `[approximate reading]`. The block size and cache mode for Table 11 are also not stated `[unknown]`.
16. **The LLaMA model in App. C.5 is not named** (Fig. 1(a) names LLaMA-3-8B) `[unknown]`.
17. **Fig. 7 has no stated setting** (benchmark, generation length, factor), and its text describes a "peak" that the plot does not show clearly (§5.10).
18. **"Often pushing speedups to 4×–6×" (§4.2).** Only four of sixteen parallel-only cells reach 4× (§5.3).
19. **Algorithm 1 does not say what happens when a block is still masked after T steps.** `[unknown; the code is the place to check, and the vault note says the official code caps the steps in its DualCache loop]`.
20. **Dream's size and checkpoint.** Tables 2 and 4 say "Dream-Base"; the text cites Dream [36]. The model size and checkpoint are not given in the text `[sourced: text search]`.
21. **Fig. 3 averages.** The text does not say which prompts or how many samples the cosine similarity is averaged over `[unknown]`.
22. **The sampling temperature is not stated** anywhere in the text. This matters for the theorem, which is about argmax `[sourced: text search]`.

**Open questions for the team.**

- Does the threshold rule ever co-reveal more than the cap `n ≤ 1/(1−τ) − 1` in practice, and when? The paper reports only the average.
- Are the co-revealed positions adjacent, from the same word, or dependent? Nobody has measured this in the paper.
- Which cache mode and which block size do we fix for every planner in Stage 2?

---

## 9. Implications for our project [hypothesis]

Everything in this section is our interpretation.

### 9.1 Mapping to our planner taxonomy

Our planner is a count rule times a grouping rule (`AGENTS.md`; [planner](../../../vault/10-research/concepts/planner.md)). The paper has no grouping rule: it has no notion of words, and it reveals positions by confidence alone, within the current block.

| Paper rule | Count rule (ours) | Grouping (ours) | Note |
|---|---|---|---|
| Threshold, τ (Alg. 1, lines 8–9) | `threshold` | `co-reveal` (team glossary) | The paper does not define a grouping rule. The team glossary says threshold is the co-reveal baseline (see [glossary](../../../vault/_meta/glossary.md)). |
| Factor, f (Alg. 1, lines 10–13) | `factor` | `co-reveal` | With f = 1 it matches the theorem's bound (§4.4). |
| Top-k (LLaDA; Fig. 5 fixed baselines k = 2, 4, 8) | `top-k` | `co-reveal` | The paper's contrast to its own rule (§1). k = 1 is the vanilla step. |
| PrefixCache, DualCache | not a planner | not a planner | A decoding cache, orthogonal to the count rule. Changes the cost per step and the logits. |

The brief asked for "threshold/factor × no grouping". I did not write "no grouping", because the taxonomy has no such entry and the team glossary already assigns threshold to co-reveal. If the team wants a "none" grouping, that is a decision for the team `[hypothesis]`. `[hypothesis: the mapping to grouping is ours; the paper is silent]`

### 9.2 What it implies for H-001

H-001 (see [H-001](../../../vault/20-hypotheses/H-001-co-reveal-broken-words.md)) says that revealing several pieces of one Spanish word in the same step increases broken words. The paper bears on that in four ways.

1. **The mechanism H-001 proposes is the one the paper's theory describes.** The paper's error is the gap between the product of marginals and the joint, which is largest when the co-revealed positions depend on each other. Pieces of one word are about as dependent as positions get in subword text `[hypothesis]`. So H-001's direction is consistent with the paper's framing. The paper does not test that claim, and its bound is worst-case.
2. **The threshold rule does not look at word boundaries or adjacency.** It reveals any positions in the block that pass `τ`. Two pieces of one word are co-revealed only if both pass `τ` in the same step. Whether that is common depends on the model's confidence over sub-word pieces. H-001 must measure this rather than assume it. `[hypothesis]` A note in the team glossary says `co-reveal` groups "piezas contiguas" for top-k; the threshold rule does not do that.
3. **The worst-case cap gives a number to check.** At τ = 0.9 the bound covers up to n = 9 positions per step; at τ = 0.7, n = 2. The H-001 analysis could record, per step, the size of the co-revealed set and whether it exceeds the cap, and whether the excess positions are pieces of the same word. `[hypothesis]`
4. **Parallelism is model-dependent at the same τ.** LLaDA on GSM8K 5-shot reaches 3.25 tokens per step at τ = 0.9 (Fig. 5a). Our smoke with Fast-dLLM v2 1.5B on 10 Spanish prompts reached 1.15 tokens per step at τ = 0.9 and 1.27 at τ = 0.7 (10 prompts, one seed) `[measured: [2026-10-26-h001-smoke](../../../vault/30-experiments/2026-10-26-h001-smoke.md)]`. These are different models and different tasks, so the numbers are not comparable `[hypothesis]`. The practical point: a threshold value does not fix how much parallelism a model produces, so H-001 must report realized tokens per step for each model, as its design already does.

**What the paper does not give us for H-001.** Any measurement of co-revealed pieces, of their adjacency, or of their dependence. The paper is about a different question (speed and accuracy on English reasoning and code) and does not test sub-word structure.

### 9.3 Speed measurement

- The paper's speed is tokens per second to EOS. Our `AGENTS.md` asks for forward passes in the loop, plus wall-clock when a cache is used. Those two can disagree, as the 27.6× against 22× example shows (§5.2).
- Separate the cache's effect from the parallel rule's effect. The cache changes the cost per forward pass and can also change the step count (Fig. 1c). A planner comparison should hold the cache mode fixed and report it.
- If we use the paper's Fig. 1(b) method (tokens per step against tokens per second), we get the same two factors the paper's numbers allow: cache 3.2×, parallel 2.5×, both 8.1×. `[hypothesis: my calculation]`

### 9.4 Batch size and the AR comparison (issue #12)

- Fig. 9 shows the same shape we would expect from issue #12: at batch 1 cached dLLM and AR throughput are close, and at batch 32 the AR model pulls well ahead (approximately 435 against 211 at length 16). That is cache-only, short generation, one A100, and an unnamed model (§5.11).
- Our measured AR run on the laptop (Qwen3-0.6B) rose from 20.9 tokens/s at batch 1 to 143.2 at batch 8, a factor of 6.9 (10 prompts, one run per batch size) `[measured: [2026-10-28-ar-laptop-smoke](../../../vault/30-experiments/2026-10-28-ar-laptop-smoke.md)]`. We do not have the same batch range for dLLMs, so we cannot yet place the two on one curve.

### 9.5 Practical settings to fix for Stage 2

- The cache mode and block size (the paper's default is PrefixCache, block 32; Table 5 and Fig. 4 show these matter).
- The refresh schedule: the main method refreshes once per block; LLaDA-V uses a refresh interval `r` (Table 10). A planner comparison should use one schedule for all planners.
- The generation length: the paper's effect of length on speedup (Tables 4–5) means results at 256 do not carry over to 1024.
- The threshold or factor value, and the factor's f, reported with the tokens per step they produce for that model.

### 9.6 The factor rule as a planner option

The factor rule enforces the theorem's bound for f = 1, and gives a single knob to trade parallelism for accuracy (§4.4, Table 11). It is a natural candidate for the Stage 2 comparison, because its per-step n depends on the sorted confidences and not on a fixed threshold. Its behaviour across models is not known `[hypothesis]`.

---

## 10. Glossary

| Term | Short definition |
|---|---|
| MDM (masked diffusion model) | Model that fills `[MASK]` tokens over several steps. |
| Confidence `c^i` | Largest probability in a position's predicted distribution. |
| Marginal | Distribution of one position, ignoring the others. |
| Joint | Distribution over several positions together. |
| Product of marginals `q` | What parallel decoding samples from: each position independently. |
| Conditional independence assumption | Treating positions as independent given the context; the source of the error in §3.3. |
| Threshold rule | Reveal all masked positions in the block with confidence ≥ τ; always reveal the most confident one. |
| Factor rule | Reveal the top n, where n is the largest with (n+1)(1 − c_(n)) < f. |
| Top-k | Reveal a fixed number k of the most confident positions per step. |
| Block-wise decoding | Decode blocks left to right; within a block, decode in parallel over steps. |
| KV cache | Stored K and V vectors of tokens, reused across forward passes. |
| PrefixCache | Caches the prompt and finished blocks; the current block and the masked suffix are recomputed each step. |
| DualCache | Caches the prompt, finished blocks and the masked suffix; only the current block is recomputed each step. |
| Refresh | Recomputing the cache for all tokens; once per block in the main method. |
| Bidirectional attention | Each position attends to every other; the reason a standard cache is invalid. |
| Tokens per second | Output tokens divided by wall-clock time to EOS (the paper's metric). |
| NFE / forward passes | Number of model calls. |
| Tokens per step | Output tokens divided by number of steps. |
| TV distance | Half the L1 distance between two distributions (0 to 1). |
| KL divergence | Information-theoretic gap between p and q, in nats. |
| `n`, `ε`, `τ`, `f`, `K`, `T`, `B` | Number of positions; marginal error bound; threshold; factor; number of blocks (Alg. 1) or total steps (App. C); steps per block; block size. |
| EOS | End-of-sequence token. |
| OOM | Out of memory. |

---

## 11. Discussion questions for the team

1. The paper's speed headline is a tokens-per-second ratio. For our Stage 2 comparison, should we report tokens per second, forward passes, or both, and which should be the primary?
2. If the threshold rule can co-reveal more than the worst-case cap, how do we decide which result to trust? Do we need a per-step log of the co-revealed set size?
3. For H-001, is the right control `one-per-word` (as the H-001 note proposes), or should we also compare with the factor rule at matched tokens per step?
4. The paper compares only against fixed k. Which baseline should Stage 2 use for "a planner that is not a count rule"?
5. Is the 3.2× cache gain at 1.00 tokens per step (Fig. 1b) the right number to show in a talk, given the paper's other cells where the gains do not multiply (§5.3)?
6. Does the approximate cache change which positions pass the threshold? If so, the H-001 comparison must use the same cache on both sides.
7. Do we need the LLaMA comparison at batch 1 and at the largest batch that fits, as issue #12 proposes, or is Fig. 9 enough to justify the design?
8. The factor value f was not reported in the text. If we use the factor rule, what value do we use, and do we report it?

---

## 12. Verification checklist

Checked by agents only. `verified_against_pdf` stays `false` until a human checks it.

- [x] Full text read: all 22 pages, text layer plus rendered pages 1, 2, 4–8, 17–20 (rendered at 110 dpi for reading).
- [x] Licence: arXiv abstract page checked on 2026-10-31; CC BY-NC-ND 4.0. NVIDIA copyright line on p.1.
- [x] Tables 1, 2, 3, 4, 5, 9, 10, 11 and 12 transcribed from the PDF text layer; Table 1 and Table 2 cross-checked against the rendered pages. Speedups recomputed where the text gives a ratio (Table 11 ratios, Table 5 differences, Fig. 1 arithmetic).
- [x] Theorem 1 and Algorithm 1 checked on rendered p.5–6.
- [x] Fig. 1 checked on rendered p.2; Figs. 4, 5, 8 on p.7, 8, 19; Fig. 7 on p.18; Fig. 9 on p.20; Fig. 3 on p.5.
- [x] Fig. 5 printed labels checked against the rendered figure; steps readings checked by 256 / tokens per step.
- [x] Mechanism of the cache (what is cached, when refreshed) checked against §3.2, Fig. 2 and Alg. 1.
- [x] Claims on seeds, variance, engine, temperature and languages checked by text search.
- [x] The vault note [fast-dllm-v1](../../../vault/10-research/papers/fast-dllm-v1.md): paper-number claims cross-checked; code claims not checked.
- [x] Our measured numbers (H-001 smoke and AR laptop run) copied from the vault notes after reading them directly. Links given.
- [x] Issue #12 read (`gh issue view 12`).
- [x] Second-agent review against the PDF: done 2026-10-31 (Sonnet, high effort); its fixes were applied.
- [ ] Human review: pending.
- [x] Figures 1, 2, 3, 4, 5, 7, 8, 9 cropped from the PDF at 180 dpi into `figures/` (team decision; private repo; the licence forbids redistribution). Each crop was checked against its caption and panel labels. Fig. 6 is not included.

Verification date: 2026-10-31. Verified by: agent (Claude Code), no human review.
