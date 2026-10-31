---
type: paper
status: draft
created: 2026-10-31
updated: 2026-10-31
author: ciro
written_by: claude-code
tags: [paper, summary, parallel-decoding, parallelbench, benchmark, grammar, languagetool, spanish, count-rule, ar-vs-dlm, h-001]
stage: 2
source: "Kang et al. (2025): ParallelBench: Understanding the Trade-offs of Parallel Decoding in Diffusion LLMs. arXiv:2510.04767v2 (published at ICLR 2026). https://arxiv.org/abs/2510.04767"
arxiv_id: "2510.04767"
verified_against_pdf: false
related: ["[[count-rule]]", "[[grouping-rule]]", "[[nfe]]", "[[H-001-co-reveal-broken-words]]", "[[2026-10-26-h001-smoke]]", "[[stage-2-efficient-planners]]", "[[open-questions]]", "[[ADR-0007-claims-and-evidence]]"]
---

# Kang et al. (2025): ParallelBench, the quality cost of parallel decoding in diffusion LLMs

> **No human review yet.** An agent (Claude Code) wrote this summary from a full read of the PDF (arXiv v2, 39 PDF pages including Appendices A to I and the references). A second agent reviewed it against the PDF (2026-10-31) and its fixes were applied; no person has checked anything here yet. Do not cite this summary as a source: cite the paper.

Claim markers used in this note:

- `[sourced: Kang et al. 2025, §x / Fig. y / Table z]`: stated by the paper in that place. Values read off a plot are marked "(approximate reading)".
- `[measured: link]`: our own run, with a link to the experiment note. Only our runs get this marker.
- `[hypothesis]`: our interpretation or design idea, not verified. Our own arithmetic is marked `[hypothesis: my calculation]`.
- `[background, not checked]`: a general definition from outside the paper that I did not verify in this session.

Figures 1 to 8 and 25 are embedded as unchanged crops of the PDF, for private team study only (see the license row in §1). Each is also described in words in §3.3, §4.4 and §7, with its axes and what it shows. Other figures are not embedded.

---

## 1. Record

| Field | Value |
|---|---|
| Title | ParallelBench: Understanding the Trade-offs of Parallel Decoding in Diffusion LLMs |
| Authors | Wonjun Kang, Kevin Galim, Seunghyuk Oh, Minjae Lee, Yuchen Zeng, Shuibai Zhang, Coleman Hooper, Yuezhou Hu, Hyung Il Koo, Nam Ik Cho, Kangwook Lee. Affiliations as printed: FuriosaAI, UW-Madison, Microsoft Research, UC Berkeley, Seoul National University, KRAFTON, Ludo Robotics. `[sourced: Kang et al. 2025, first page]` |
| Version read | arXiv v2. The arXiv stamp reads "23 Jun 2026", and the header reads "Published as a conference paper at ICLR 2026". The abstract page shows v1 as "Submitted on 6 Oct 2025" (checked 2026-10-31). I read v2 only, so I cannot say what changed from v1. |
| Citation key | "Kang et al. 2025", using the arXiv year, the same rule as the Kim et al. note. |
| Link | https://arxiv.org/abs/2510.04767. Local PDF: `../../pdfs/2510.04767-parallelbench-understanding-the-trade-offs-of.pdf` (git-ignored). The first page also lists a project page (parallelbench.github.io), a leaderboard, and code at github.com/furiosa-ai/ParallelBench. I did not open these. |
| License | **arXiv non-exclusive distribution license.** The abstract page's "view license" link points to `licenses/nonexclusive-distrib/1.0/` (checked 2026-10-31 with curl). This license does not allow redistribution, so the figure crops embedded here (Figs. 1 to 8 and 25, in `figures/`) are for private team study only. They must be removed before this repo or this summary is ever made public. Tables are reproduced as numbers with citation. If the team reads the license as also excluding tables, reduce §5.1, §5.2 and §7.6 to descriptions. |
| Venue | ICLR 2026 (conference paper, per the v2 header). |
| Paper type | Benchmark plus analysis. Three parts: (i) an information-theoretic bound on the error of parallel decoding (§4); (ii) controlled synthetic list-operation case studies (§4, §6, Appendix E.2); (iii) a benchmark, ParallelBench, of 17 tasks, evaluated on dLLMs and AR LLMs (§5, §6). **The paper does not propose a new decoding method.** `[sourced: Kang et al. 2025, §1, §5]` |
| Models | dLLMs: LLaDA 8B (Nie et al. 2025), LLaDA 1.5 8B (Zhu et al. 2025), Dream 7B (Ye et al. 2025b), DiffuCoder (Gong et al. 2025), and Mercury (closed-source, Inception Labs; the authors had no control over its parallel setting). AR: Llama 3.1 8B, Llama 3.2 3B, Qwen2.5 3B, Qwen2.5 7B, Qwen3 4B, and Claude 3.5 Haiku (called "Claude Haiku 3.5" in the tables). Also: LLaDA 1.0 (Appendix H.2, Fig. 28), Vicuna-1.5-7B with Medusa heads (Appendix I), and a 90M SEDD model (Appendix E.5). `[sourced: Kang et al. 2025, §6, §C, App. E.5, App. H.1, App. I]` |
| Hardware | **Not stated for the main benchmark runs.** Latency measurements: one A100 80 GB, batch size 1 (App. F.4). Fine-tuning: one A100, about 2 hours per run (App. E.2). SEDD pre-training: 24 hours on eight A100s (App. E.5). `[sourced: Kang et al. 2025, App. E.2, E.5, F.4]` |
| Benchmarks | ParallelBench: 17 tasks in three categories (Waiting Line, Text Writing, Puzzles; Table 2). Reference benchmarks used only for comparison: GSM8K, MATH, IFEval, HumanEval (Fig. 6, App. F.1, F.3). |
| Why we read it | It is the closest existing template for our question: how much quality is lost as the number of tokens revealed per step grows, for a fixed count rule (top-k) and an adaptive one (threshold), with an oracle upper bound. Its grammar metric is also the nearest analogue to our broken-word metric from H-001, and the paper argues that lexical and semantic metrics miss this kind of loss. |

---

## 2. The question and why it matters for our project

### 2.1 The paper's question

A dLLM can reveal several tokens per forward pass. At each step it predicts every masked position, and within a step it treats the revealed tokens as independent given the past. That ignores dependencies among them. The paper asks three things:

1. How much error does this assumption cause, even for an ideal model? `[sourced: Kang et al. 2025, §1, §4]`
2. Do the standard benchmarks (math, code) expose that error? The authors say they do not. `[sourced: Kang et al. 2025, Abstract, §1]`
3. Do current parallel decoding rules (top-k, threshold) choose the right amount of parallelism for each task? `[sourced: Kang et al. 2025, Abstract, §6]`

### 2.2 Short answer from the paper

- **Theory.** For a model that is independent within each step, the error (KL divergence to the true distribution) is at least the sum, over steps, of the conditional total correlation of the tokens revealed together. This bound holds even for an ideal model, so better training does not remove it. `[sourced: Kang et al. 2025, §4, Thm. 1, Remark 1]`
- **Synthetic lists.** The error is zero for Copy and Replace Index, bounded for Replace Random (limit log2 e ≈ 1.44 bits), and unbounded for Shuffle. `[sourced: Kang et al. 2025, §4.1, Table 1]`
- **Benchmark.** dLLMs lose quality quickly under top-k parallelism, including on tasks the authors call trivial for humans and AR models. Threshold rules do better, but they remain far from an oracle. `[sourced: Kang et al. 2025, §1, §6, App. F.2]`
- **Fixed vs adaptive.** Top-k degrades steeply as tokens per step rise. Threshold is more favourable at conservative thresholds, but at aggressive thresholds it degrades through "unpredictable unmasking spikes". `[sourced: Kang et al. 2025, §6, Fig. 7]`

### 2.3 Why it matters for our project

1. **The curve we need.** Stage 2 compares planners on quality against forward passes at matched compute (`../../../vault/50-maps/stage-2-efficient-planners.md`). The paper's Fig. 7 plots accuracy against tokens per step for top-k and threshold rules, with an oracle. That is the same kind of curve, so its design is a template for ours. `[sourced: Kang et al. 2025, Fig. 7; hypothesis: the mapping to our curve is ours]`
2. **A grammar metric as the failure detector.** The paper shows that ROUGE-L and BERTScore barely move with parallelism, while the grammar score and inclusion accuracy fall. `[sourced: Kang et al. 2025, §5, App. D.6, Fig. 18]` This is the argument for a grammar-type metric in Spanish, and a warning that a semantic metric would miss our failure mode.
3. **A mechanism H-001 can use.** The theory says quality loss is driven by dependencies among tokens revealed in the same step. H-001 names one such dependency: pieces of one word revealed together (`../../../vault/20-hypotheses/H-001-co-reveal-broken-words.md`). `[hypothesis]` The paper studies sentence- and list-level dependencies, not sub-word pieces, so the transfer is ours to justify.
4. **Threshold is not automatically adaptive.** On the paper's Replace Random task, a threshold rule either decodes fully in parallel and fails, or decodes one token at a time and succeeds. It never finds a useful middle ground (§4.3). `[sourced: Kang et al. 2025, Table 1, §4.2.2; hypothesis: the application to our `threshold` rule is ours]` Our H-001 smoke already showed a conservative threshold (τ = 0.9) with almost no parallelism: 1.15 tokens per step, and 9 of 10 outputs identical to τ = 1.0. `[measured: ../../../vault/30-experiments/2026-10-26-h001-smoke.md]`
5. **AR vs dLLM.** The paper's AR comparisons are not matched in parallelism (§7.13), so we cannot take an AR vs dLLM ranking from it. Its protocol (same prompts, same settings, a grammar metric) can still be reused.

### 2.4 Limits of applicability

English-only tasks as shown in the paper; synthetic or generated tasks; short outputs (32 to 64 tokens for most tasks); a benchmark, not a planner; a theory that assumes an ideal factorized model. `[sourced: Kang et al. 2025, §8; our observations in §8.3]`

---

## 3. Concepts needed to read the paper

### 3.1 Masked diffusion decoding

An AR model produces one token per forward pass, left to right. A masked diffusion LM (MDLM) starts with the response filled with `[MASK]` tokens. At each step it predicts a distribution for every masked position at once. Then it **unmasks** (commits) some positions and leaves the rest masked for later steps. Because it predicts all masked positions, it can commit several at once, and it does not have to go left to right. The paper calls this "any-order" decoding and "parallel" decoding. `[sourced: Kang et al. 2025, §1, §3]`

The paper's notation: the decoder runs T steps. S_t is the set of positions committed at step t, and S_<t is everything committed before. `[sourced: Kang et al. 2025, §3]`

### 3.2 Tokens per step and forward passes

If each step commits k tokens, a sequence of length L takes about L/k steps, and each step is one forward pass. The x-axis of most of the paper's plots is "# Tokens per Step", which for top-k equals k. `[sourced: Kang et al. 2025, Fig. 3, Fig. 7]` The paper does not define the x-axis explicitly for threshold rules, which commit a variable number of tokens. `[hypothesis: for threshold, the plotted value is the measured average, not stated in the text]`

Speed: App. F.4 measures latency on one A100 at batch size 1 and finds that the time-quality curve "mirrors" the tokens-per-step curve, so the authors use tokens per step as the speed proxy. `[sourced: Kang et al. 2025, App. F.4, Fig. 27]`

### 3.3 Conditional independence and the factorization error

Within a step, the model samples the revealed tokens from a product of independent marginals. For a step that reveals positions S_t given the context, the model's distribution is P(S_t | X, S_<t) = ∏ P(y_i | X, S_<t). The paper's assumption is conditional independence within the step: the product form. `[sourced: Kang et al. 2025, §3]`

A product distribution cannot represent a dependency. The true joint P is a product only if its tokens are independent. The paper's key example is a travel question, "Pick a random city for travel: New York, New Orleans, Mexico City, or Panama City?". "New York" and "Mexico City" are valid answers, but "New City" is not (Fig. 1, left). Fig. 1 also shows, for lists of three items, 44.4% one-step accuracy for Replace Random and 22.2% for Shuffle (middle), and the three benchmark categories (right). `[sourced: Kang et al. 2025, §1, Fig. 1]`

![Figure 1: ParallelBench overview. Left: parallel decoding can produce "New City". Middle: list-operation accuracies 44.4% and 22.2%. Right: the benchmark covers easy- to hard-to-parallelize tasks](figures/fig1-parallelbench-overview.png)

*Figure 1 from Kang et al. 2025, arXiv 2510.04767, arXiv non-exclusive license. Reproduced for private team study only (license does not allow redistribution). Cropped from the PDF, content unchanged.*

**Worked example.** Suppose the true distribution over two positions (first and second word of a city) is P(New York) = 0.5 and P(Mexico City) = 0.5, with no other mass. The marginals are P(y1 = New) = 0.5, P(y1 = Mexico) = 0.5, P(y2 = York) = 0.5, and P(y2 = City) = 0.5.

| Output (y1 y2) | True P | Product of marginals Q |
|---|---|---|
| New York | 0.5 | 0.25 |
| Mexico City | 0.5 | 0.25 |
| New City (invalid) | 0 | 0.25 |
| Mexico York (invalid) | 0 | 0.25 |

If both positions are revealed in one parallel step, half of the samples are invalid. The cross-entropy argument shows that the best product approximation is the product of the marginals. The KL divergence from P to that product is KL(P || Q) = Σ P log2(P/Q) = 0.5 + 0.5 = **1 bit**. The total correlation is C = (H(y1) + H(y2)) − H(Y) = (1 + 1) − 1 = **1 bit**. The two agree, so the bound is tight here. `[hypothesis: my calculation; the bound itself is sourced from Kang et al. 2025, Eq. (1) and Thm. 1, which cite Huang et al. 2022]`

If the two positions are revealed one after the other, P(y2 | y1 = New) puts all mass on York, and the sample is exact, with zero KL. `[hypothesis: my calculation]`

**Why some distributions cannot be represented.** One parallel step can only produce a product distribution over the positions it reveals. Any true joint with C > 0 lies outside that family, so no amount of training can remove the gap in one step. Fine-tuning does not help for those tasks (§7.8). The paper's theorem makes this precise for any factorized model. `[sourced: Kang et al. 2025, §4, Thm. 1; hypothesis: the "cannot be represented" phrasing is our summary]`

### 3.4 Total correlation

The conditional total correlation of a set of outputs Y given input X is C(Y|X) = Σ_i H(y_i|X) − H(Y|X), measured in bits. `[sourced: Kang et al. 2025, §3, after Eq. (1)]` Intuition: the sum of the single-token uncertainties minus the joint uncertainty. It is zero exactly when the tokens are independent given X. A deterministic output has all entropies zero, so C = 0, even if it is long. That is why Copy has C = 0 regardless of length. `[hypothesis: intuition is ours; the zero cases are sourced in §4.1]`

### 3.5 Theorems 1 and 2 in words

- **Theorem 1 (Eq. 2).** For a factorized model that decodes in T steps, the minimum achievable KL divergence to the data distribution is at least L_T = Σ_t E[C(S_t | X, S_<t)]. The bound is tight when the per-token marginals are exact. `[sourced: Kang et al. 2025, §4, Thm. 1]`
- **Boundary cases (Remark 1).** With one step, L_1 = C(Y|X). With one token per step, L = 0. `[sourced: Kang et al. 2025, Remark 1]`
- **Theorem 2.** The optimal bound L_T never increases as T grows. More steps means smaller sets, so less dependency is left inside each set. `[sourced: Kang et al. 2025, §4, Thm. 2, Remark 2]`
- The bound concerns the distribution (KL), not any one sample's correctness. The paper links the two in §4.2 with explicit calculations. `[hypothesis: our reading]`

### 3.6 Count rules and orders in this paper

- **Top-k (static).** Reveal exactly k positions per step. The positions are chosen by a score: random, left-to-right, confidence (the paper's name for the score of the chosen token), margin, or entropy. `[sourced: Kang et al. 2025, §3, §6, App. D.1]`
- **Threshold (adaptive).** Reveal every position whose score exceeds γ. If none exceeds γ, reveal the single best one. `[sourced: Kang et al. 2025, §3, §4.2]` The paper's definition of confidence is not restated in the parts I read. `[hypothesis: confidence is the probability of the chosen token, the usual meaning]`
- **Margin and entropy.** Margin is m = p1 − p2, the gap between the two most likely tokens. Entropy is the Shannon entropy of the full output distribution. `[sourced: Kang et al. 2025, App. D.1]`
- **Factor-based.** Sort the confidences c(1) ≥ c(2) ≥ …, and choose the largest n such that (n + 1)(1 − c(n)) < f. The paper uses f ∈ {0.7, 1.0, 1.3, 1.6, 1.9}. `[sourced: Kang et al. 2025, App. D.2]`
- **Semi-autoregressive (semi-AR).** Split the sequence into blocks decoded left to right. Inside a block, use any top-k or threshold rule. `[sourced: Kang et al. 2025, §3, App. D.4]`

### 3.7 Remasking

In standard masked diffusion, a revealed token is fixed. Remasking samplers (ReMDM, RCR) allow earlier tokens to be revised. `[sourced: Kang et al. 2025, §7, App. E.4]`

### 3.8 The metrics

- **Accuracy.** Binary exact match against one of the valid answers. Used for Waiting Line and Puzzles. `[sourced: Kang et al. 2025, §C]`
- **Grammar score.** 1 if the output is grammatically correct, 0 otherwise, computed with "the tool from Morris (2025)". The reference is `language-tool-python`, version 2.9.4. `[sourced: Kang et al. 2025, §C, References]` The paper does not name LanguageTool in its text, and it does not say which rule categories count or how a 0 is triggered (§10). See §9.4.
- **ROUGE-L.** Overlap with a reference summary, used for Summarization. `[sourced: Kang et al. 2025, §C]` Background: ROUGE-L is based on the longest common subsequence. `[background, not checked]`
- **BERTScore.** Semantic similarity to the input, used for Paraphrasing. `[sourced: Kang et al. 2025, §C]` Background: it compares contextual token embeddings. `[background, not checked]`
- **1 − BLEU.** Used for Paraphrasing. It penalizes outputs too close to the original sentence. `[sourced: Kang et al. 2025, §C]` Background: BLEU is n-gram precision against a reference. `[background, not checked]`
- **Inclusion accuracy.** 1 if every requested word appears in the output, used for Words-to-Sentence. `[sourced: Kang et al. 2025, §C]`

### 3.9 Evaluation settings

- One-shot prompting (one solved example in the prompt) for Waiting Line and Puzzles. Zero-shot for Text Writing. `[sourced: Kang et al. 2025, §C]`
- Greedy decoding, except "infilling" tasks, which use temperature 1.0. `[sourced: Kang et al. 2025, §C]` In §4.2.3, infilling means the formatting tokens are pre-filled and only the list positions are generated. `[sourced: Kang et al. 2025, §4.2.3]` The paper does not list which benchmark tasks count as infilling. `[hypothesis: probably the insert, replace and remove tasks]`
- Maximum generated tokens: 32 for Waiting Line, 64 for Puzzles and Text Writing. `[sourced: Kang et al. 2025, §C]`

### 3.10 The oracle

For each sample, the oracle picks the smallest threshold (equivalently, the smallest number of steps) that still gives the best achievable accuracy. It then averages the accuracy and the number of steps across samples and tasks. `[sourced: Kang et al. 2025, App. F.2]` It uses correctness labels to choose the threshold, so it is an upper bound, not a method. `[hypothesis: our reading]`

### 3.11 Mapping to our vocabulary

| Paper term | Our term (AGENTS.md, ADR-0001) | Note |
|---|---|---|
| Top-k with a score (confidence, margin, entropy, random) | count rule `top-k`, with a scoring rule for which positions | The paper's "top-k" also names the position score. `[sourced: Kang et al. 2025, §3]` |
| Left-to-Right Top-k | count rule `top-k` with a left-to-right order | Closest to our ordering rules. `[hypothesis: mapping is ours]` |
| Threshold, γ | count rule `threshold`, τ in our configs | Same idea; our τ is the paper's γ. |
| Factor, f | count rule `factor` | Same idea. |
| Semi-AR block length | a constraint on which positions can be revealed together | `[hypothesis: our mapping; the paper does not use the grouping word]` |
| Tokens per step | L / (forward passes), the inverse of NFE per token | Our NFE is counted in the decode loop (AGENTS.md). |
| AR decoding (one token per step) | AR baseline, top-k with k = 1 | The paper has no parallel AR setting except Medusa (App. I). |

The paper does not separate a count rule from a grouping rule the way we do. Its set S_t is whatever the rule picks. So its experiments cannot test our one-per-word vs co-reveal distinction. `[hypothesis: our reading]`

---

## 4. Theory (§4 and Appendix A)

### 4.1 Table 1, reproduced

Table 1 is reproduced from the page-6 image. The paper's column headers read "Acc. (Greedy, Top-k)" and "Acc. (Greedy, Threshold)".

| Task | C(Y\|X) for finite n | lim n→∞ C(Y\|X) | Acc., greedy, top-k | Acc., greedy, threshold |
|---|---|---|---|---|
| Copy & Replace Index | 0 | 0 | 1 | 1 |
| Replace Random | (n−1)[log2(n) − log2(n−1)] | log2(e) ≈ 1.44 | 0.5 if k = 2; 0 if k > 2 | 1 if γ ≥ (n−1)/n; else 0 |
| Shuffle | n·log2(n) − log2(n!) | ∞ | Eq. (5) | 1 if γ > 0.5 |

`[sourced: Kang et al. 2025, Table 1, p. 6]`

### 4.2 Data distribution perspective: what C measures

**Copy and Replace Index.** Each output token is fixed by the input, so C = 0. An ideal model can decode these in parallel with no distribution error. `[sourced: Kang et al. 2025, §4.1]` This is the key contrast: Replace Index looks hard for the model (below 50% one-by-one in Fig. 3c), but it is easy in theory.

**Replace Random.** Exactly one randomly chosen item is replaced, so all other items must stay the same. The paper gives C = (n−1)[log2 n − log2(n−1)], which is bounded and approaches log2 e as n grows. `[sourced: Kang et al. 2025, §4.1, Eq. (3)]`

Check (my arithmetic): for n = 2, the two equally likely outputs give C = 1 bit, matching the formula. For n = 3, the three equally likely outputs give H(Y) = log2 3 ≈ 1.585 bits, and each position has H(1/3) ≈ 0.918 bits, so C = 3 × 0.918 − 1.585 ≈ 1.17 bits, which matches 2·log2(3/2). `[hypothesis: my calculation]`

**Shuffle.** The output is a random permutation, so each item appears exactly once. The paper gives C = n·log2(n) − log2(n!), which is unbounded. `[sourced: Kang et al. 2025, §4.1, Eq. (4)]` Check (my arithmetic): for n = 3, 3·log2(3) − log2(6) ≈ 4.755 − 2.585 ≈ 2.17 bits. `[hypothesis: my calculation]`

**Several tokens per step.** The paper's general formula is L_T = Σ_t |S_t| · log2(k_t) − log2(n!), where k_t = n − Σ_{j<t} |S_j| is the number of items still unplaced at step t. With two tokens per step, L_{n/2} = log2( n!! / (n−1)!! ), which goes to infinity. `[sourced: Kang et al. 2025, §4.1]` Check (my arithmetic): for n = 4 with two steps of two tokens, 2·log2(4) + 2·log2(2) − log2(24) = 6 − 4.585 ≈ 1.415 bits = log2(8/3). `[hypothesis: my calculation]` The authors' point: even two tokens per step leave Shuffle's error unbounded.

### 4.3 Decoding strategy perspective

**Top-k on Shuffle.** The paper's Eq. (5) gives the accuracy as a product over steps:

Acc(k) = ∏_{i=1}^{n/k} P(n − (i−1)k, k) / (n − (i−1)k)^k

with three limiting cases: k = n gives n!/n^n → 0; k = 2 gives (n−1)!!/n!! → 0; and k = 1 gives 1. The same holds for greedy and temperature sampling. `[sourced: Kang et al. 2025, §4.2.1, Eq. (5)]` The paper does not define P(m, k) explicitly. `[hypothesis: P(m, k) is the number of ordered choices of k distinct items from m, consistent with the limits]`

Checks (my arithmetic, using the formula above):
- k = n = 3: 3!/3³ = 22.2%. This matches the Fig. 1 number for parallel Shuffle with three items.
- k = 2, n = 6: (5)!!/(6)!! = 15/48 ≈ 31.3%. The k = 2 point at n = 6 in Fig. 2a reads about 31 (approximate reading). Consistent with the 31.3% predicted.
- k = 2, n = 16: 15!!/16!! ≈ 19.6%. The k = 2 point at n = 16 in Fig. 2a reads about 19 (approximate reading). Consistent.

`[hypothesis: my calculation]`

**Top-k on Replace Random.** Under greedy decoding (assuming k divides n), at every step before the last each position keeps its original token, because its keep probability exceeds the replace probability. Only at the final step, when k positions remain, can the replacement happen. With k = 2 it succeeds with probability 0.5 × 0.5 + 0.5 × 0.5 = 0.5 (one of the two replaced, the other kept). With k > 2 all remaining positions are kept, so the task fails. `[sourced: Kang et al. 2025, §4.2.1]` Under temperature sampling, one-step accuracy is Acc(n) = ((n−1)/n)^(n−1), which tends to 1/e ≈ 0.37. `[sourced: Kang et al. 2025, §4.2.1]` Check (my arithmetic): for n = 3 this gives (2/3)² = 44.4%, which matches the Fig. 1 number. `[hypothesis: my calculation]`

**Threshold on Shuffle.** With γ > 0.5, the confidence of each item is 1/m when m tokens remain masked. Since 1/m ≤ 0.5 < γ for m ≥ 2, the threshold never fires for more than one token, so decoding becomes one-by-one and accuracy is 1. `[sourced: Kang et al. 2025, §4.2.2]`

**Threshold on Replace Random.** Under greedy decoding, each position's original token has confidence (n−1)/n, and the replacement has 1/n. If (n−1)/n > γ, all positions pass at once, the list is returned unchanged, and the task fails. If γ ≥ (n−1)/n, no position passes, so one token is revealed per step, and the task succeeds. `[sourced: Kang et al. 2025, §4.2.2, Table 1]`

**What this means for a threshold rule.** On Replace Random the rule either goes fully parallel and fails, or fully sequential and succeeds. It never finds an intermediate parallelism that is still correct. The safe γ depends on the list length n: γ ≥ (n−1)/n, so n ≤ 1/(1−γ). For example, γ = 0.9 is safe only up to n = 10, and γ = 0.95 up to n = 20 (my arithmetic). `[hypothesis: my calculation from the sourced condition]` Shuffle is safe for any n once γ > 0.5. `[sourced: Kang et al. 2025, §4.2.2]` **So a single fixed threshold does not stay safe across list lengths for both tasks.** This is our reading, not an argument the paper makes in these words: the paper only says that Shuffle and Replace Random show opposite trends with γ (Fig. 2e), "indicating the difficulty of achieving high accuracy for both tasks". Note also that in both idealized tasks the "safe" setting is one-by-one decoding (Shuffle with γ > 0.5, Replace Random with γ ≥ (n−1)/n), so safety here means no speedup. `[hypothesis: the reading is ours; the conditions are sourced]`

**A boundary inconsistency.** §4.2 says threshold rules unmask positions "exceeding" γ. Table 1 writes "γ ≥ (n−1)/n". The equality case γ = (n−1)/n is therefore ambiguous. `[sourced: Kang et al. 2025, §4.2, Table 1]`

### 4.4 Empirical validation (Fig. 2)

Fig. 2 (below) shows five panels on synthetic list tasks, with LLaDA 1.5 fine-tuned on each task and then tested with infilling (formatting tokens pre-filled). The x-axis is the list length n, except in panel (e), where it is the threshold γ. `[sourced: Kang et al. 2025, Fig. 2, §4.2.3]`

![Figure 2: Empirical validation on list operations. (a) Shuffle, temperature 1; (b) Shuffle, greedy; (c) Replace Random, temperature 1; (d) Replace Random, greedy; (e) Confidence Threshold, n = 10](figures/fig2-synthetic-list-validation.png)

*Figure 2 from Kang et al. 2025, arXiv 2510.04767, arXiv non-exclusive license. Reproduced for private team study only (license does not allow redistribution). Cropped from the PDF, content unchanged.*

- **(a) Shuffle, temperature 1, top-k.** k = 1 stays near 100%. k = 2 falls from about 31% at n = 6 to about 19% at n = 14 and 16 (roughly 31, 25, 24, 22, 19, 19 for n = 6 to 16). k = n is near 0. (approximate reading) The k = 2 curve decreases slowly and is not yet at zero at n = 16, which fits the claim that the limit is zero as n grows. `[sourced: Kang et al. 2025, Fig. 2a, approximate reading; §4.2.3]`
- **(b) Shuffle, greedy, top-k.** k = 1 is near 100%. k = 2 is close to 0 across the range. k = n is 0. `[sourced: Kang et al. 2025, Fig. 2b, approximate reading]`
- **(c) Replace Random, temperature 1, top-k.** k = 1 is near 100%. k = 2 stays around 80 to 90%. k = n is around 30 to 40%, close to the 1/e prediction. `[sourced: Kang et al. 2025, Fig. 2c, approximate reading; §4.2.3]`
- **(d) Replace Random, greedy, top-k.** k = 1 is near 100%. k = 2 is noisy, between about 33% (n = 12) and 53% (n = 6 and 10), roughly in line with the 0.5 prediction but not exact. k = n is 0. `[sourced: Kang et al. 2025, Fig. 2d, approximate reading]`
- **(e) Threshold, n = 10.** Shuffle is about 20% at γ = 0.5 and 100% from γ = 0.6. Replace Random is 0 up to about γ = 0.8, then rises steeply to 100% at γ = 1.0. At γ = 0.9, the plotted value is about 40% (approximate reading). Table 1 predicts 1 at γ = 0.9 for n = 10 (γ ≥ (n−1)/n = 0.9), so the curve does not step where the table says it should. Note that γ = 0.9 is exactly the equality case of Table 1's "γ ≥ (n−1)/n". Likewise Shuffle at γ = 0.5, exactly the equality case of "γ > 0.5", is about 20%, not 100%. The paper discusses neither point. Its only sentence on panel (e) says Shuffle and Replace Random show "opposite trends" with γ. `[hypothesis: at an equality case, a fine-tuned model with noisy confidences is sometimes above γ and sometimes below it, so an intermediate value is expected; untested]` The sampling setting for panel (e) is not stated. `[sourced: Kang et al. 2025, Fig. 2e, approximate reading; hypothesis: the mismatch may come from the unstated sampling setting or from the ideal-model assumption]`

### 4.5 What the theory does not show

- It bounds the KL divergence of an ideal factorized model. It does not predict the accuracy of any real model. `[sourced: Kang et al. 2025, §4]`
- For real data, C is intractable. The paper says so and cites an approximation with a trained transformer (Huang et al. 2022). `[sourced: Kang et al. 2025, §4]`
- The threshold analysis uses greedy or temperature sampling on symmetric list tasks. `[sourced: Kang et al. 2025, §4.2]`
- Theorem 2 is about the optimal partition. A real planner is not an optimal partition. `[hypothesis: our reading]`

---

## 5. The benchmark: ParallelBench

### 5.1 Overview

Table 2, reproduced from the text layer (the table is printed as text, and the category labels are as printed):

| Category | Task | #Samples | Metric |
|---|---|---|---|
| Waiting Line (one-shot) | Copy, Sort, Reverse, Shuffle, Replace Index, Replace Random, Insert Index, Insert Random, Remove Index, Remove Random (10 tasks) | 100 each | Accuracy |
| Text Writing (zero-shot) | Summarization | 100 | Grammar, ROUGE-L |
| | Paraphrasing | 100 | Grammar, BERTScore, (1 − BLEU) |
| | Words-to-Sentence (easy), (medium), (hard) | 100 each | Grammar, Accuracy (inclusion) |
| Puzzle (one-shot) | Latin Square (4×4) | 100 | Accuracy |
| | Sudoku (4×4) | 108 | Accuracy |

`[sourced: Kang et al. 2025, Table 2, §5]` Total: 17 tasks. The paper gives no reason for the 108 Sudoku samples. `[sourced: Kang et al. 2025, Table 2]`

### 5.2 Dependency taxonomy (Tables 5 and 6)

Table 5, Waiting Line, reproduced from the text layer:

| Task | Copy | Reverse | Replace Index | Replace Random | Shuffle | Insert Index | Insert Random | Remove Index | Remove Random | Sort |
|---|---|---|---|---|---|---|---|---|---|---|
| Ideal token dependency | Zero | Zero | Zero | Medium | Very High | Zero | Medium | Zero | Medium | Zero |
| Constraint type | N/A | N/A | N/A | Global | Global | N/A | Global | N/A | Global | N/A |

`[sourced: Kang et al. 2025, Table 5, App. F.1]`

Table 6, Text Writing and Puzzles, reproduced from the page-30 image:

| Task | Paraphrasing | Summarization | W2S (Easy) | W2S (Medium) | W2S (Hard) | Sudoku | Latin Square |
|---|---|---|---|---|---|---|---|
| Ideal token dependency | Low | Low | Medium | High | Very High | Zero | Very High |
| Constraint type | Local | Local | Local | Local | Local | N/A | Global |

`[sourced: Kang et al. 2025, Table 6, App. F.1]`

These are the authors' qualitative labels. The paper does not compute C for any ParallelBench task. `[sourced: Kang et al. 2025, Tables 5–6 and captions; observation: no computed values]`

### 5.3 Waiting Line family (10 tasks)

The scenario is a customer queue. Names are drawn from lists of first and last names generated with Gemini 2.5 Pro. Each task applies one operation to a list of n names. The number of names n controls difficulty. The output must be the final list, and scoring is exact match. `[sourced: Kang et al. 2025, §5, §C, Table 3]`

Each task probes one list operation, and the dependency label comes from Table 5:

- **Copy** (zero dependency). Repeat the list exactly. Probes whether the model can track a long list.
- **Sort** (zero dependency). Put the names in alphabetical order by last name. Probes a global ordering over the list. The label is zero, but accuracy is still near 0 for most models at n = 15 (Table 7). See §10.
- **Reverse** (zero dependency). Reverse the list. The paper attributes differences between methods here to model capacity, not dependency. `[sourced: Kang et al. 2025, §6]`
- **Shuffle** (very high dependency; the paper's most extreme task). Produce a random permutation that is different from the original. Each name appears exactly once, which creates a global constraint. `[sourced: Kang et al. 2025, §4.1, Table 5]`
- **Replace Index** (zero dependency). Replace the name at a given index with a given name. Probes exact positional editing.
- **Replace Random** (medium dependency). Replace one randomly chosen name with a given name. Probes the "exactly one changes" dependency from §4.2.
- **Insert Index** (zero dependency). Insert a new name at a given position.
- **Insert Random** (medium dependency). Insert a new name at a random position.
- **Remove Index** (zero dependency). Remove the name at a given position.
- **Remove Random** (medium dependency). Remove one random name.

Table 3 gives one prompt and answer for each task. Its prompts are in English. `[sourced: Kang et al. 2025, Table 3]`

### 5.4 Text Writing (5 tasks, zero-shot)

- **Summarization** (SAMSum, 100 dialogue examples). Metrics: grammar and ROUGE-L. The output is constrained by a rich input, so C stays small. `[sourced: Kang et al. 2025, §5, §C, Table 2]`
- **Paraphrasing** (ChatGPT-Paraphrases, 100 examples, Vorobev & Kuznetsov 2023). Metrics: grammar, BERTScore, 1 − BLEU. Also constrained by the input, so C is low. `[sourced: Kang et al. 2025, §5, §C, App. B.2]`
- **Words-to-Sentence (W2S)**. The model gets four words and must write one coherent sentence that contains them. Metrics: grammar and inclusion accuracy. The word sets were generated with Gemini 2.5 Pro. Easy means semantically aligned words, medium means more complex but aligned words, and hard means complex words that are hard to connect. `[sourced: Kang et al. 2025, §5, §C]` The three difficulty levels are described in Table 6. Table 3 gives one example per level; the three example word sets are dog/park/ball/throw, apple/river/table/happy, and algorithm/river/symphony/moss. `[hypothesis: I assume they are in easy, medium, hard order; the paper does not say so explicitly]`

Why W2S is hard: the output is free, so the input gives little context. Each word the model writes changes the choices that follow, and the number of valid sentences is large. `[sourced: Kang et al. 2025, §5]`

### 5.5 Puzzles (2 tasks, one-shot)

- **Sudoku 4×4** (108 samples, from the dataset of Ye et al. 2025b). Each puzzle has a unique solution, so C = 0 in theory. `[sourced: Kang et al. 2025, §5, Table 2]`
- **Latin Square 4×4** (100 samples, random symbols). The square has many valid solutions, so C > 0. The model must commit to one of them, and the paper argues that this makes it harder to parallelize than Sudoku. `[sourced: Kang et al. 2025, §5, App. F.1]`

### 5.6 Generation and evaluation details

- Data sources: names from Gemini 2.5 Pro; 4×4 Latin-square prompts generated by the authors; Sudoku from Ye et al. 2025b; SAMSum; ChatGPT-Paraphrases; and Gemini 2.5 Pro for the word sets. `[sourced: Kang et al. 2025, §C]`
- Greedy decoding, except infilling (temperature 1.0). Maximum tokens: 32 for Waiting Line, 64 for Puzzles and Text Writing. `[sourced: Kang et al. 2025, §C]`
- The paper says it "primarily report[s] the grammar score in the main body" and gives the full breakdown in Section H.1. The definition of the grammar score is in §C; H.1 holds the numbers (Tables 7–9). `[sourced: Kang et al. 2025, §C, App. H.1]`

---

## 6. Experimental setup

### 6.1 Models and where they appear

- **LLaDA 1.5 (main focus).** Fig. 3 (10 of the 17 tasks; all 17 are in Fig. 29), Fig. 5 (semi-AR), Fig. 7 (speed-quality), Fig. 8 (advanced techniques), and most of Appendices D and E. `[sourced: Kang et al. 2025, §6, §7, App. D–F]`
- **Dream 7B.** Averaged with LLaDA 1.5 for the task-characterization analysis (App. F.1). Full results in Fig. 30. Also the APD method (App. E.1). `[sourced: Kang et al. 2025, App. E.1, F.1, Fig. 30]`
- **DiffuCoder.** Full results in Fig. 31. `[sourced: Kang et al. 2025, Fig. 31]`
- **LLaDA 1.0.** Full results in Fig. 28. `[sourced: Kang et al. 2025, App. H.2]`
- **Mercury and AR LLMs.** Waiting Line with n from 5 to 20 (Fig. 4), and a fixed comparison at n = 15 with 128 output tokens (Tables 7–9). `[sourced: Kang et al. 2025, §6, App. H.1]`
- **Medusa on Vicuna-1.5-7B.** App. I. `[sourced: Kang et al. 2025, App. I]`
- **SEDD (90M), absorbing vs uniform.** App. E.5, Fig. 25. `[sourced: Kang et al. 2025, App. E.5]`

### 6.2 Unmasking methods and their grids

- Top-k: Random, Confidence, Left-to-Right, Margin, Entropy. `[sourced: Kang et al. 2025, §6, App. D.1]`
- Threshold: Confidence with γ ∈ {0.5, 0.6, …, 1.0}. `[sourced: Kang et al. 2025, §6]`
- Factor-based: f ∈ {0.7, 1.0, 1.3, 1.6, 1.9}. `[sourced: Kang et al. 2025, App. D.2]`
- Semi-AR: block lengths 2, 4, 8, 16, 32. `[sourced: Kang et al. 2025, Fig. 5]`
- KV cache: PrefixCache from Fast-dLLM (Wu et al. 2025). `[sourced: Kang et al. 2025, App. D.3]`
- Parallelism grid on the x-axis: 1, 2, 4, 8, 16, 32 tokens per step. `[sourced: Kang et al. 2025, Fig. 3]`

### 6.3 Hardware and compute

See §1. The paper does not state the GPU for the main benchmark runs. `[sourced: Kang et al. 2025, App. E.2, E.5, F.4]`

### 6.4 Statistics

The paper reports point values only. It gives no seeds, no number of runs, and no confidence intervals for the benchmark results. Waiting Line tasks have 100 samples each. `[sourced: Kang et al. 2025, Table 2, §C; observation: no CIs or seeds appear in the parts I read]`

---

## 7. Results, section by section

Figures 1 to 8 and 25 are embedded as crops (see §1 for the license). Each figure is also described below with its axes, the conditions shown, and what it shows.

### 7.1 Figure 3: LLaDA 1.5 on 10 of the 17 tasks (the main result)

**Layout.** Figure 3 has ten panels in total, not all 17 tasks: five Waiting Line tasks (a–e: Copy, Reverse, Replace Index, Replace Random, Shuffle), three Text Writing tasks (f–h: Paraphrasing, W2S easy, W2S hard) and two Puzzles (i–j). The other seven tasks (Sort, Insert Index, Insert Random, Remove Index, Remove Random, Summarization, W2S medium) appear only in the appendix (full LLaDA 1.5 results are Fig. 29, not read numerically in this summary). In each panel, the x-axis is "# Tokens per Step" (1, 2, 4, 8, 16, 32) and the y-axis runs 0 to 100. Four curves: Random Top-k, Left-to-Right Top-k, Confidence Top-k, and Confidence Threshold (stars). The y-axis is labelled "Accuracy" in all panels. For the Text Writing panels (f–h), the plotted value is the grammar score, as the text describes. `[sourced: Kang et al. 2025, Fig. 3, §6; §C for the grammar score]` The panels show no error bars. `[sourced: Kang et al. 2025, Fig. 3]`

![Figure 3: LLaDA 1.5 on ParallelBench: five Waiting Line, three Text Writing and two Puzzle tasks, accuracy versus tokens per step for Random, Left-to-Right and Confidence Top-k and Confidence Threshold](figures/fig3-llada15-all-tasks.png)

*Figure 3 from Kang et al. 2025, arXiv 2510.04767, arXiv non-exclusive license. Reproduced for private team study only (license does not allow redistribution). Cropped from the PDF, content unchanged.*

**Panel by panel (approximate readings).**

- **(a) Copy.** All four curves stay near 100% at every parallelism level. `[sourced: Kang et al. 2025, Fig. 3a, §6]`
- **(b) Reverse.** The curves diverge at low parallelism and converge near 20 to 25% at 32 tokens per step. The paper attributes the differences to model capacity, not dependency, since Reverse has C = 0. `[sourced: Kang et al. 2025, Fig. 3b, §6, approximate reading]`
- **(c) Replace Index.** Flat, between roughly 25 and 40% at every level. One-by-one accuracy is below 50%, and it stays stable under parallelism. `[sourced: Kang et al. 2025, Fig. 3c, §6, approximate reading]`
- **(d) Replace Random.** Near 100% at one token per step. All top-k curves drop as parallelism rises. Confidence Threshold holds up longer than the top-k curves at low parallelism. `[sourced: Kang et al. 2025, Fig. 3d, §6, approximate reading]`
- **(e) Shuffle.** The steepest drop of the Waiting Line panels, reaching near 0 by about 8 to 16 tokens per step. `[sourced: Kang et al. 2025, Fig. 3e, §6, approximate reading]`
- **(f) Paraphrasing (grammar).** Near 100% at one token per step, then a gradual decline. At 32 tokens per step the best top-k curve is roughly 25%. `[sourced: Kang et al. 2025, Fig. 3f, §6, approximate reading]`
- **(g) W2S (easy), grammar.** Starts near 100% and drops faster than Paraphrasing. `[sourced: Kang et al. 2025, Fig. 3g, §6, approximate reading]`
- **(h) W2S (hard), grammar.** The steepest of the Text Writing panels. Left-to-Right Top-k is near 0 from 4 tokens per step and Confidence Top-k near 0 from 16, but Random Top-k stays at about 13 to 14% at 16 and 32 tokens per step. `[sourced: Kang et al. 2025, Fig. 3h, §6, approximate reading]`
- **(i) Sudoku.** One-by-one accuracy is low (between about 5 and 40%, depending on the method), and all top-k curves fall to near zero. `[sourced: Kang et al. 2025, Fig. 3i, §6, approximate reading]`
- **(j) Latin Square.** Starts at about 40 to 50%, and drops to near 0 by 16 to 32 tokens per step. `[sourced: Kang et al. 2025, Fig. 3j, §6, approximate reading]`

The text summarizes the panels: "Latin Square outperforms the harder Sudoku under one-by-one decoding, but this advantage disappears with increased parallelism." `[sourced: Kang et al. 2025, §6]`

### 7.2 Comparison across tasks (text, §6)

The paper's reading of Fig. 3 is:

- **Copy** stays near-perfect at all parallelism levels, as C = 0 predicts.
- **Replace Index vs Replace Random** reverse their order. One-by-one, Replace Random is near-perfect and Replace Index is below 50%. Under parallelism, Replace Index stays stable and Replace Random degrades rapidly. This is the prediction of §4: C = 0 for Replace Index, and C > 0 for Replace Random. `[sourced: Kang et al. 2025, §6, §4]`
- **Shuffle** is the steepest. `[sourced: Kang et al. 2025, §6]`
- **Text Writing** tasks start near-perfect and degrade at increasingly steep rates: Paraphrasing, then W2S (easy), then W2S (hard). The paper explains this by the size of the candidate space and the strength of the dependencies. `[sourced: Kang et al. 2025, §6]`

### 7.3 Comparison across unmasking methods (text, §6)

- **Threshold vs top-k.** Confidence Threshold outperforms top-k at conservative thresholds, but "suffers rapid degradation at aggressive thresholds due to unpredictable unmasking spikes". `[sourced: Kang et al. 2025, §6]`
- **Confidence vs Random top-k.** When C = 0 (Reverse, Replace Index), Confidence top-k beats Random top-k. When C > 0 (Replace Random, Shuffle), Random top-k beats Confidence top-k. `[sourced: Kang et al. 2025, §6]` The paper's explanation for C = 0 is that model imperfection is the limit, so unmasking confident tokens first helps. It gives no explanation for the reversal on C > 0. `[hypothesis: the reversal's cause is not given in the paper]`
- **Conclusion.** "No universally superior unmasking method exists, with performance varying by task." `[sourced: Kang et al. 2025, §6]`

### 7.4 Semi-autoregressive decoding (Fig. 5, App. D.4)

**Figure 5.** The x-axis is block length (2, 4, 8, 16, 32). The y-axis is accuracy. Two groups of curves are shown, with random top-2 decoding: W2S (easy) and W2S (hard), which are Text Writing tasks, and Replace (Random) and Shuffle, which are Waiting Line tasks. `[sourced: Kang et al. 2025, Fig. 5, §6]` Approximate readings:

- W2S (easy) rises from about 40 at block 2 to about 92 at block 32. `[sourced: Kang et al. 2025, Fig. 5, approximate reading]`
- W2S (hard) rises from about 8 at block 2 to about 85 at block 32. `[sourced: Kang et al. 2025, Fig. 5, approximate reading]`
- Replace (Random) starts near 81, dips to about 51 at block 4, and reaches about 73 at 16 and 32. `[sourced: Kang et al. 2025, Fig. 5, approximate reading]`
- Shuffle starts near 98, dips to about 47 at block 4, and reaches about 81 at 32. `[sourced: Kang et al. 2025, Fig. 5, approximate reading]`

![Figure 5: Semi-AR results, accuracy versus block length, for W2S (easy), W2S (hard), Replace (Random) and Shuffle](figures/fig5-semi-ar-block-length.png)

*Figure 5 from Kang et al. 2025, arXiv 2510.04767, arXiv non-exclusive license. Reproduced for private team study only (license does not allow redistribution). Cropped from the PDF, content unchanged.*

**Reading.** Text Writing prefers large blocks, which allow any-order decoding. Waiting Line prefers block length 2, which is left to right and helps match formatting tokens around the names. `[sourced: Kang et al. 2025, §6, App. D.4]` The paper concludes that "optimizing both tasks simultaneously" is difficult. `[sourced: Kang et al. 2025, §6]`

**Figure 6 (broad coverage, App. F.1).** A scatter plot. The x-axis is labelled "Parallelizability (Easier → Harder)", and §6 says rightward means greater degradation. App. F.1 defines it as the center of mass Σ k·score_k / Σ score_k of the score over tokens per step, and then says "a smaller value on the x-axis therefore indicates that the task is harder to parallelize". Read literally, a larger center of mass means the score holds up to larger k (easier), which is the opposite of the plot label. The paper is therefore inconsistent about the axis direction (the plot label and §6 agree with each other; F.1 contradicts them). `[hypothesis: the plotted x is probably a flipped or rescaled version of this metric; the paper does not say]` The y-axis is order preference: the slope of performance against block length at k = 2, so points higher up prefer left-to-right, and points lower down prefer any-order decoding. `[sourced: Kang et al. 2025, App. F.1, Fig. 6]` Shuffle is at the far right, and Words-to-Sentence, Latin Square, Insert Random and Sort sit toward the right as well. IFEval, GSM8K and MATH sit in the left half and HumanEval near the middle (about level with Paraphrasing), so the cluster is only loosely "narrow". GSM8K and MATH are at the very top (they prefer left-to-right), and HumanEval is near the bottom (any-order). `[sourced: Kang et al. 2025, App. F.1, Fig. 6, approximate reading from the figure]` The paper's point: the existing benchmarks occupy a narrow range, and ParallelBench spans a broad range of difficulty. `[sourced: Kang et al. 2025, §6]`

![Figure 6: Broad coverage of ParallelBench: tasks plotted by parallelizability (x) and order preference (y)](figures/fig6-benchmark-coverage.png)

*Figure 6 from Kang et al. 2025, arXiv 2510.04767, arXiv non-exclusive license. Reproduced for private team study only (license does not allow redistribution). Cropped from the PDF, content unchanged.*

### 7.5 Speed-quality trade-off and the oracle (Fig. 7, App. F.2)

**Figure 7.** The x-axis is tokens per step, from 0 to 35. The y-axis is accuracy, averaged over all 17 tasks. `[sourced: Kang et al. 2025, Fig. 7, App. F.2]` Three things need care:

1. The average mixes task types. Text Writing is scored by the grammar score in the main body, but App. F.2 says only "accuracy averaged over all 17 benchmark tasks". The paper does not say which Text Writing metric enters the average. `[sourced: Kang et al. 2025, App. F.2; open question in §10]`
2. Model: LLaDA 1.5 only. `[sourced: Kang et al. 2025, App. F.2]`
3. Speed is tokens per step, not wall-clock time. App. F.4 shows the latency curve has the same shape. `[sourced: Kang et al. 2025, App. F.4]`

**Curves (approximate readings).** Random, Left-to-Right and Confidence top-k start at about 70 to 80% at one token per step, and fall to about 12 to 15% at 32 tokens per step. Confidence Threshold starts near 80%, stays above about 60% up to about 10 tokens per step (about 72% near 9 and about 62% near 10.5), and falls to about 43% near 14.5 tokens per step. The oracle star sits at about 12 tokens per step and about 82% accuracy. `[sourced: Kang et al. 2025, Fig. 7, approximate reading]` An arrow in the figure marks the gap between the threshold curve and the oracle. Roughly, the threshold curve gives about 80% at about 3 tokens per step, while the oracle gives about 82% at about 12 to 13, a factor of about 4 in tokens per step at similar accuracy (approximate reading). `[hypothesis: my calculation from the plot]`

![Figure 7: Speed-quality trade-off, accuracy averaged over tasks versus tokens per step, with the oracle star](figures/fig7-speed-quality-oracle.png)

*Figure 7 from Kang et al. 2025, arXiv 2510.04767, arXiv non-exclusive license. Reproduced for private team study only (license does not allow redistribution). Cropped from the PDF, content unchanged.*

**What the figure shows.** The top-k curves drop steeply. The threshold curve is better at the same tokens per step. The oracle shows room for improvement: at a given accuracy, it reaches much higher parallelism than the threshold curve. `[sourced: Kang et al. 2025, §6, App. F.2]`

**Oracle caveat.** The oracle is an upper bound, and it uses correctness labels to pick each sample's threshold, so no deployable method can match it. Its gap is an estimate of how much a better per-sample rule could gain on these tasks. `[hypothesis: our reading; the paper says "substantial room for future research"]`

**Time-quality (App. F.4, Fig. 27).** Single A100 80 GB, batch size 1. The latency curve "mirrors" the tokens-per-step curve, so tokens per step is a sufficient speed proxy in this setting. `[sourced: Kang et al. 2025, App. F.4]` Only batch size 1 is measured. Batch behaviour is not studied here. `[observation]` Issue #12 raises batch size as a separate question. `[hypothesis: links to our issue #12]`

### 7.6 AR LLMs and Mercury vs dLLMs (Fig. 4, Tables 7–9, App. H.1)

**Figure 4.** Waiting Line with n from 5 to 20. Five panels: (a) Mercury, (b) Claude 3.5 Haiku, (c) Qwen2.5 3B, (d) Qwen3 4B, (e) Qwen2.5 7B. Two curves per panel: Reverse (open red circles) and Shuffle (open blue triangles). The y-axis is accuracy. `[sourced: Kang et al. 2025, Fig. 4]` The figure does not state the number of samples per point. Approximate readings:

- **Mercury.** Reverse stays near 100 across all n. Shuffle is near 100 up to about n = 11, about 85 to 95 for n = 12 to 16 (Table 7 gives 92.0 at n = 15), then falls to about 67 at n = 17 and 18, about 50 at n = 19 and about 40 at n = 20. `[sourced: Kang et al. 2025, Fig. 4a, approximate reading]`
- **Claude 3.5 Haiku.** Both curves stay at about 100 across all n. `[sourced: Kang et al. 2025, Fig. 4b, approximate reading]`
- **Qwen2.5 3B.** Both curves fall from about 100 at n = 5 to near 0 by n = 17 to 20. `[sourced: Kang et al. 2025, Fig. 4c, approximate reading]`
- **Qwen3 4B.** Reverse falls to about 40 at n = 20. Shuffle stays near 100 until about n = 15, then falls to about 75 at n = 20. `[sourced: Kang et al. 2025, Fig. 4d, approximate reading]`
- **Qwen2.5 7B.** Reverse falls to about 30 at n = 20. Shuffle falls to about 22. `[sourced: Kang et al. 2025, Fig. 4e, approximate reading]`

![Figure 4: Waiting Line accuracy versus number of names, Reverse and Shuffle, for Mercury, Haiku 3.5, Qwen2.5 3B, Qwen3 4B and Qwen2.5 7B](figures/fig4-mercury-vs-ar-waiting-line.png)

*Figure 4 from Kang et al. 2025, arXiv 2510.04767, arXiv non-exclusive license. Reproduced for private team study only (license does not allow redistribution). Cropped from the PDF, content unchanged.*

**The paper's reading.** Mercury is near-perfect on Reverse but falls on Shuffle, while the AR models score higher on Shuffle than on Reverse. In the figure this holds clearly only for Qwen3 4B (at n = 20, Shuffle about 78 vs Reverse about 42). For Qwen2.5 7B, Shuffle is below Reverse at n = 20 (about 22 vs 31), Qwen2.5 3B is about equal (both near 0), and Haiku is 100 on both (approximate readings). The paper concludes that Mercury "struggles to adaptively adjust its parallelism". `[sourced: Kang et al. 2025, §6]` Note that the text's "fails with Shuffle" is stronger than the figure at n = 15 (see §10).

**Table 7 (Waiting Line, n = 15, 128 output tokens), reproduced from the page-33 image.** The paper says dLLMs use k = 2 and no semi-AR, and that Mercury's setting is not controlled. Bold and underline marks are dropped because the paper does not define them.

| Model / Dataset | Copy | Sort | Rev. | Shuff. | Ins. Ind. | Ins. Rand. | Rem. Ind. | Rem. Rand. | Rep. Ind. | Rep. Rand. |
|---|---|---|---|---|---|---|---|---|---|---|
| LLaDA (Nie et al., 2025) | 100.0 | 0.0 | 97.0 | 21.0 | 14.0 | 85.0 | 18.0 | 82.0 | 15.0 | 58.0 |
| LLaDA 1.5 (Zhu et al., 2025) | 100.0 | 0.0 | 99.0 | 18.0 | 14.0 | 86.0 | 21.0 | 77.0 | 15.0 | 70.0 |
| Dream 7B (Ye et al., 2025b) | 100.0 | 0.0 | 91.0 | 87.0 | 27.0 | 81.0 | 32.0 | 62.0 | 27.0 | 99.0 |
| DiffuCoder (Gong et al., 2025) | 58.0 | 0.0 | 28.0 | 32.0 | 9.0 | 51.0 | 10.0 | 35.0 | 19.0 | 57.0 |
| Mercury (Inception Labs et al., 2025) | 100.0 | 0.0 | 100.0 | 92.0 | 63.0 | 95.0 | 15.0 | 90.0 | 28.0 | 98.0 |
| Qwen2.5 3B (Yang et al., 2024) | 100.0 | 0.0 | 4.0 | 10.0 | 39.0 | 96.0 | 19.0 | 72.0 | 19.0 | 53.0 |
| Qwen2.5 7B (Yang et al., 2024) | 100.0 | 1.0 | 65.0 | 85.0 | 39.0 | 100.0 | 11.0 | 73.0 | 16.0 | 88.0 |
| Qwen3 4B (Yang et al., 2025a) | 100.0 | 0.0 | 75.0 | 97.0 | 77.0 | 89.0 | 43.0 | 47.0 | 67.0 | 92.0 |
| Llama 3.1 8B (Grattafiori et al., 2024) | 100.0 | 64.0 | 100.0 | 96.0 | 50.0 | 93.0 | 22.0 | 63.0 | 23.0 | 88.0 |
| Llama 3.2 3B (Grattafiori et al., 2024) | 100.0 | 30.0 | 83.0 | 92.0 | 20.0 | 35.0 | 17.0 | 64.0 | 13.0 | 70.0 |
| Claude Haiku 3.5 (Anthropic, 2024) | 100.0 | 5.0 | 100.0 | 100.0 | 31.0 | 100.0 | 29.0 | 100.0 | 32.0 | 100.0 |

`[sourced: Kang et al. 2025, Table 7, App. H.1]`

**Table 8 (Text Writing), reproduced from the page-33 image.** The paper's H.1 text says the dLLM settings are the same as for Table 7, but it does not say explicitly whether Tables 8 and 9 use n = 15 or the zero-shot setting of §C. `[sourced: Kang et al. 2025, App. H.1; open question in §10]`

| Model / Dataset | Para. Grammar | Para. BERT | Para. 1-BLEU | Summ. Grammar | Summ. ROUGE-L | W2S (easy) Grammar | W2S (easy) Acc. | W2S (medium) Grammar | W2S (medium) Acc. | W2S (hard) Grammar | W2S (hard) Acc. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LLaDA (Nie et al., 2025) | 96.0 | 95.2 | 82.1 | 85.0 | 43.2 | 86.0 | 80.0 | 92.0 | 90.0 | 73.0 | 82.0 |
| LLaDA 1.5 (Zhu et al., 2025) | 95.0 | 95.2 | 83.4 | 77.0 | 42.9 | 89.0 | 83.0 | 88.0 | 92.0 | 72.0 | 84.0 |
| Dream 7B (Ye et al., 2025b) | 91.0 | 93.5 | 52.5 | 85.0 | 40.3 | 89.0 | 61.0 | 75.0 | 75.0 | 56.0 | 83.0 |
| DiffuCoder (Gong et al., 2025) | 86.0 | 94.2 | 54.7 | 78.0 | 41.9 | 87.0 | 53.0 | 87.0 | 72.0 | 73.0 | 59.0 |
| Mercury (Inception Labs et al., 2025) | 98.0 | 95.2 | 84.4 | 93.0 | 31.1 | 99.0 | 80.0 | 100.0 | 94.0 | 99.0 | 84.0 |
| Qwen2.5 3B (Yang et al., 2024) | 100.0 | 94.7 | 84.8 | 95.0 | 38.2 | 99.0 | 54.0 | 99.0 | 80.0 | 96.0 | 73.0 |
| Qwen2.5 7B (Yang et al., 2024) | 99.0 | 95.5 | 83.5 | 97.0 | 38.9 | 99.0 | 71.0 | 95.0 | 82.0 | 98.0 | 75.0 |
| Qwen3 4B (Yang et al., 2025a) | 98.0 | 94.9 | 86.2 | 93.0 | 34.8 | 97.0 | 78.0 | 95.0 | 81.0 | 99.0 | 86.0 |
| Llama 3.1 8B (Grattafiori et al., 2024) | 99.0 | 93.3 | 92.0 | 97.0 | 39.4 | 97.0 | 92.0 | 96.0 | 98.0 | 99.0 | 90.0 |
| Llama 3.2 3B (Grattafiori et al., 2024) | 99.0 | 92.9 | 88.8 | 97.0 | 36.4 | 98.0 | 75.0 | 96.0 | 94.0 | 99.0 | 70.0 |
| Claude Haiku 3.5 (Anthropic, 2024) | 99.0 | 92.3 | 96.2 | 99.0 | 34.3 | 100.0 | 93.0 | 98.0 | 97.0 | 99.0 | 84.0 |

`[sourced: Kang et al. 2025, Table 8, App. H.1]`

**Table 9 (Puzzles), reproduced from the page-33 image.**

| Model / Dataset | Sudoku | Latin Square |
|---|---|---|
| LLaDA (Nie et al., 2025) | 14.8 | 36.0 |
| LLaDA 1.5 (Zhu et al., 2025) | 30.6 | 35.3 |
| Dream 7B (Ye et al., 2025b) | 95.4 | 34.7 |
| DiffuCoder (Gong et al., 2025) | 16.7 | 10.0 |
| Mercury (Inception Labs et al., 2025) | 11.1 | 59.0 |
| Qwen2.5 3B (Yang et al., 2024) | 2.8 | 16.0 |
| Qwen2.5 7B (Yang et al., 2024) | 1.9 | 88.0 |
| Qwen3 4B (Yang et al., 2025a) | 0.0 | 90.0 |
| Llama 3.1 8B (Grattafiori et al., 2024) | 0.0 | 24.0 |
| Llama 3.2 3B (Grattafiori et al., 2024) | 0.0 | 12.0 |
| Claude Haiku 3.5 (Anthropic, 2024) | 21.3 | 98.0 |

`[sourced: Kang et al. 2025, Table 9, App. H.1]`

**Reading the tables.** The paper's text says Mercury gets 100% on Reverse (Table 7: 100.0) but not a perfect score on Shuffle (92.0). It says Latin Square is "rather challenging for Mercury" (59.0), while "easier for most LLMs that decode tokens one by one". It also says Mercury "exceeds or matches the performance of open-source models on most tasks". `[sourced: Kang et al. 2025, App. H.1]` Three things to note:

- **Sort.** Table 5 labels Sort as zero dependency, yet most models score near 0 at n = 15. The paper does not discuss this. `[sourced: Kang et al. 2025, Tables 5, 7]` `[hypothesis: most likely the capacity effect the paper invokes for Reverse, not stated]`
- **Puzzles.** The Sudoku result for Dream 7B (95.4) is far above the others. The paper does not discuss it. `[sourced: Kang et al. 2025, Table 9]`
- **W2S (hard).** Grammar ranges from 56.0 (Dream 7B) to 99.0 (Llama and Qwen models). The gap is larger than for the easier levels. `[sourced: Kang et al. 2025, Table 8]`

**Why this is not a matched comparison.** See §7.13.

### 7.7 Existing benchmarks (App. F.3, Fig. 26)

On GSM8K, IFEval and MATH, with LLaDA 1.5, accuracy declines slightly as tokens per step rise. Even at one token per step, these benchmarks are already hard, so model capacity dominates. The paper concludes that these benchmarks cannot show whether a method controls its parallelism with task difficulty, which is why ParallelBench is needed. `[sourced: Kang et al. 2025, App. F.3, Fig. 26]`

### 7.8 Additional techniques (§7, App. E)

Figure 8 shows Waiting Line with LLaDA 1.5 and Random Top-k (Replace Idx. red circles, Replace Rand. blue triangles, Shuffle green squares; x = tokens per step, y = accuracy): (a) pretrained, (b) fine-tuning, (c) chain-of-thought, (d) ReMDM, (e) RCR. Approximate readings in (b): Replace Idx. is about 100 at 1 token per step, about 77 at 8 and about 100 at 32. Replace Rand. falls from about 100 to about 0 at 32, and Shuffle is about 9 at 4 and about 0 beyond. `[sourced: Kang et al. 2025, Fig. 8, approximate reading]`

![Figure 8: Waiting Line results with LLaDA 1.5 (Random Top-k): (a) pretrained, (b) fine-tuning, (c) chain-of-thought, (d) ReMDM, (e) RCR](figures/fig8-advanced-techniques.png)

*Figure 8 from Kang et al. 2025, arXiv 2510.04767, arXiv non-exclusive license. Reproduced for private team study only (license does not allow redistribution). Cropped from the PDF, content unchanged.*

- **Fine-tuning (App. E.2, Figs. 8b, 20, 21).** LLaDA 1.5 was fine-tuned on each Waiting Line task with 20,000 training and 5,000 validation examples, for 10 epochs, with AdamW at batch size 32, learning rate 1e-5, and LoRA (rank 128; the second LoRA setting's symbol is lost in the text layer, with the value 256). `[sourced: Kang et al. 2025, App. E.2]` Result: one-by-one accuracy reaches near 100% on all tasks, including Replace Index, which went from below 50% to nearly 100%. Replace Index stays high under parallelism. Replace Random and Shuffle still degrade. The paper's reading: an ideal model can learn the target distribution when C = 0, but cannot fix the dependency problem when C > 0. `[sourced: Kang et al. 2025, §7, App. E.2, Fig. 8b, approximate reading; hypothesis: the mechanism is the paper's own claim]`
- **Chain-of-thought (App. E.3, Figs. 8c, 22; Table 4).** One-shot examples were generated with GPT-4.1 mini. The output limit rose from 32 to 256 tokens. CoT improves results, especially under parallel decoding. `[sourced: Kang et al. 2025, App. E.3, §7]` The paper says CoT cannot be a fundamental fix "due to using 8 more output tokens". The text layer may have lost a multiplication sign here, since 32 to 256 is eight times. `[sourced: Kang et al. 2025, §7; hypothesis: "8×" is likely the intended meaning]` A CoT run also changes the output length, so it is not a compute-matched comparison. `[hypothesis: our reading]`
- **Remasking (App. E.4, Figs. 8d, 8e, 23, 24).** ReMDM and RCR, training-free. A single ReMDM revision step (n = 1) was best. Neither improved Waiting Line results. `[sourced: Kang et al. 2025, §7, App. E.4]`
- **Uniform transition matrix (App. E.5, Fig. 25).** SEDD (90M) with absorbing vs uniform noise, fine-tuned for 32 epochs. The text gives the setup but no result sentence. Approximate readings, which I have not verified against any statement in the paper: Replace Index rises from near 0 at the fewest steps to about 76 to 85% by 8 to 32 steps and about 87% at 64 and 128 for both. Replace Random is higher for uniform at 16 to 128 steps (about 82 vs 74 at 128). Shuffle reaches about 53 for uniform and 39 for absorbing at 128 steps, but at 64 steps absorbing is higher (about 42 vs 34), so uniform is not better at every step count. `[sourced: Kang et al. 2025, Fig. 25, approximate reading; result not described in the text]`

![Figure 25: SEDD 90M, absorbing vs uniform, on Replace Index, Replace Random and Shuffle versus total steps](figures/fig25-sedd-absorb-vs-uniform.png)

*Figure 25 from Kang et al. 2025, arXiv 2510.04767, arXiv non-exclusive license. Reproduced for private team study only (license does not allow redistribution). Cropped from the PDF, content unchanged.*
- **Other unmasking methods (App. E.1, Fig. 19).** SlowFast Sampling (Wei et al. 2025) and DUS (Luxembourg et al. 2025) are worse than confidence threshold. WINO (Hong et al. 2025) is better. APD (Israel et al. 2025, on Dream) beats threshold at high parallelism but not at low. `[sourced: Kang et al. 2025, App. E.1]` The paper says all of them remain far below the oracle. `[sourced: Kang et al. 2025, App. E.1]`

### 7.9 Other appendix results (App. D)

- **D.1, Margin and entropy top-k (Figs. 9, 10).** They perform similarly to Confidence top-k. `[sourced: Kang et al. 2025, App. D.1]`
- **D.2, Factor-based (Figs. 11, 12).** Same trend as threshold, but over a narrower range of tokens per step. `[sourced: Kang et al. 2025, App. D.2]`
- **D.3, KV cache (Fig. 13).** PrefixCache lowers accuracy in general, but keeps the same shape: degradation under parallelism. `[sourced: Kang et al. 2025, App. D.3]`
- **D.4, Semi-AR with k = 2 (Figs. 14, 15).** Text Writing improves as block length grows. Waiting Line shows the opposite. `[sourced: Kang et al. 2025, App. D.4]`
- **D.5, Longer outputs (Figs. 16, 17).** Waiting Line with n = 21 to 24 and 128 tokens. Paraphrasing on XSum with 256 tokens. Words-to-Sentence with "ten-sentence generation (n = 7)" and 256 tokens. Except for Copy, one-by-one decoding already performs poorly, and Random top-k collapses toward zero. `[sourced: Kang et al. 2025, App. D.5]` The paper's stated reason: "limited model capacity significantly amplifies parallel decoding degradation". `[sourced: Kang et al. 2025, App. D.5]`
- **D.6, Additional metrics (Fig. 18).** ROUGE-L and BERTScore show only mild degradation under parallelism. Inclusion accuracy behaves like standard accuracy and declines clearly. `[sourced: Kang et al. 2025, App. D.6, Fig. 18]` This is the paper's main argument for the grammar and inclusion metrics. `[sourced: Kang et al. 2025, §5, App. D.6]`

### 7.10 Failure cases (App. G)

The paper shows four examples, with LLaDA 1.5 and confidence top-2 decoding. `[sourced: Kang et al. 2025, App. G]`

| Task | Input (abridged) | Model output | What the paper says fails |
|---|---|---|---|
| Waiting Line, Shuffle | ["Jack Burns", "Jessica Martin", "Tyler Lopez"] | ["Jessica Lopez", "Jack Burns", "Tyler Martin"] | Two first and last names swapped. The conditional independence assumption in action. |
| Summarization | Conversation about a shared afternoon | "Missy gets out of work at 6 pm and she drinks drinks after dinner." | The word "drinks" repeated in adjacent positions. A common parallel-decoding artifact. |
| Paraphrasing | "How do I deal with a rude student?" | "What strategies can I use to handle an disrespectful student?" | "an disrespectful": the article depends on the next word, a dependency weakened under parallel decoding. |
| W2S | Words: ball, bridge, elephant, open | "The elephant walked across the the old bridge, looking carrying an open ball." | A duplicated article ("the the") and a wrong verb sequence ("looking carrying"). |

### 7.11 Autoregressive parallel decoding with Medusa (App. I)

The paper forces Medusa heads on Vicuna-1.5-7B to decode a fixed 1 to 5 tokens per step. Quality drops sharply when going from 1 to 2 tokens per step, even on Copy. Puzzles are very low at all settings. The paper concludes that PARALLELBENCH "effectively evaluates arbitrary parallel decoding architectures". `[sourced: Kang et al. 2025, App. I, Fig. 33 (not read numerically)]` This is the only parallel AR experiment in the paper. `[sourced: Kang et al. 2025, App. I]`

### 7.12 Fixed vs adaptive count rules (synthesis)

What the paper shows, in one place:

1. **Fixed top-k degrades early.** On Replace Random and Shuffle, top-k accuracy falls to about 0 as tokens per step rise. `[sourced: Kang et al. 2025, §4.2.1, Fig. 3d–e, Fig. 7]`
2. **Threshold is better, but not safe.** It is better on Waiting Line and Text Writing at conservative thresholds, and fails at aggressive ones. `[sourced: Kang et al. 2025, §6, Fig. 2e]`
3. **Threshold's behaviour depends on the task.** On Replace Random, the threshold rule is either fully sequential or fully parallel, and the safe γ depends on n (§4.3). `[sourced: Kang et al. 2025, Table 1; hypothesis: the consequence is ours]`
4. **The oracle gap is large.** The oracle reaches much higher parallelism at similar accuracy. `[sourced: Kang et al. 2025, App. F.2, Fig. 7]`
5. **Adaptivity is what is missing.** The paper's conclusion: "current parallel decoding strategies struggle to adapt their degree of parallelism based on task difficulty". `[sourced: Kang et al. 2025, Abstract, §8]`

The paper does not test any rule that uses dependency information, and it does not test our planner families. Its only adaptive rules are the existing threshold and factor rules. `[observation]`

### 7.13 AR vs dLLM quality at matched settings (synthesis)

**The paper does not run a matched comparison.** The reasons, from the parts already read:

- **Parallelism.** dLLMs in Tables 7–9 are at k = 2, with no semi-AR. The AR rows do not state their decoding setting. Mercury's setting is uncontrolled. `[sourced: Kang et al. 2025, App. H.1]` `[hypothesis: the AR rows are one token per forward pass, the standard AR setting; the paper does not say so]`
- **Lengths and list sizes.** Table 7 uses n = 15 and 128 tokens. Fig. 4 uses n from 5 to 20. Fig. 3 uses n from 3 to 6. Three different settings for "Waiting Line". `[sourced: Kang et al. 2025, §6, App. H.1, Fig. 4]`
- **Model sizes.** dLLMs and AR models differ in size and training. Claude 3.5 Haiku is closed. `[sourced: Kang et al. 2025, §6]`
- **Compute.** None of the comparisons is matched in forward passes or wall-clock time.
- **Medusa.** The only parallel AR experiment shows the same parallelism penalty on AR models when they are forced to decode several tokens per step. `[sourced: Kang et al. 2025, App. I]`

What the comparison does support, with caveats: at the paper's settings, the strongest AR models (Llama 3.1 8B, Qwen3 4B, Claude Haiku 3.5) score 96 to 100 on Shuffle and 88 to 100 on Replace Random, and Qwen2.5 7B, Qwen3 4B and Haiku score 88 to 98 on Latin Square (Tables 7, 9). This does not hold for every AR model: Qwen2.5 3B scores 10 on Shuffle and 16 on Latin Square, and Llama 3.1 8B and Llama 3.2 3B score 24 and 12 on Latin Square. LLaDA and LLaDA 1.5 score low on Shuffle (21, 18) and Replace Random (58, 70), but Dream 7B, also a dLLM at k = 2, scores 87 and 99, so the weakness is not shared by every dLLM here. Dream 7B is also the strongest open dLLM on Sudoku (95.4). `[sourced: Kang et al. 2025, Tables 7, 9]` These numbers are one configuration each, from one run each, with no CIs. `[observation]`

---

## 8. Conclusions and limitations

### 8.1 The paper's conclusions

1. "dLLMs with parallel decoding can suffer severe quality degradation in real-world scenarios." `[sourced: Kang et al. 2025, §8]`
2. "Existing decoding strategies fail to adaptively adjust parallelism based on task difficulty for optimal speed-quality trade-offs." `[sourced: Kang et al. 2025, §8]`
3. The synthetic analysis shows that dependency gives an inherent limit on parallel decoding. `[sourced: Kang et al. 2025, §4, §8]`

### 8.2 Limitations stated by the paper

- Benchmark coverage: "broader coverage of real-world scenarios would be beneficial". `[sourced: Kang et al. 2025, §8]`
- Short outputs: "we primarily analyzed short output sequences". Longer-output results are preliminary (App. D.5). `[sourced: Kang et al. 2025, §8, App. D.5]`
- Future work: using ParallelBench to develop new unmasking methods. `[sourced: Kang et al. 2025, §8]`
- Capacity: the authors keep n small on purpose, to "focus on parallel decoding effects rather than model capacity limitations". `[sourced: Kang et al. 2025, §6]`

### 8.3 Limitations we see [hypothesis]

Everything in this subsection is our observation or inference.

1. **English only.** The paper does not discuss language at all. Every prompt and dataset shown is English (Table 3, §C). Whether the same dependency pattern holds for a language with rich morphology, such as Spanish, is untested. `[observation; hypothesis for Spanish]`
2. **Synthetic and generated tasks.** Names and word sets were generated with Gemini 2.5 Pro. Puzzles are small (4×4). The tasks are chosen to be easy in content and hard in dependency. `[observation]`
3. **Binary, rule-based grammar score.** One error gives a 0. The paper does not describe which rules count. On long outputs, a binary score saturates. `[observation; sourced: Kang et al. 2025, §C]`
4. **Exact-match accuracy is all or nothing.** One wrong name in a 15-name list scores 0. `[observation; sourced: Kang et al. 2025, §C]`
5. **Capacity confound.** The paper's own longer-output results show capacity effects that swamp parallel decoding effects. `[sourced: Kang et al. 2025, App. D.5]`
6. **No CIs, seeds or run counts.** The benchmark results are point values. `[observation; sourced: Kang et al. 2025, §C]`
7. **Mixed metric in Fig. 7.** The oracle curve averages tasks scored with different metrics. `[observation; sourced: Kang et al. 2025, App. F.2]`
8. **Unmatched comparisons.** See §7.13.
9. **Greedy decoding.** Most results use greedy decoding, so they describe one deterministic decoder. `[sourced: Kang et al. 2025, §C]`
10. **No hardware for the main runs.** Speed claims are for batch size 1 on A100 only. `[sourced: Kang et al. 2025, App. F.4]`

---

## 9. Implications for our project [hypothesis]

Everything here is our interpretation. The numbers from the paper are sourced. Numbers from our runs are measured and linked.

### 9.1 What the protocol borrows for Stage 2

1. **A quality-vs-tokens-per-step curve per count rule.** Each planner gets one curve, as in Fig. 7. The x-axis is tokens per step, which equals L / NFE, so it fits our NFE count (AGENTS.md). `[hypothesis]`
2. **An upper bound per task, from an oracle.** The oracle gives a bound on what a per-sample rule could gain. It needs correctness labels, so it is an analysis tool, not a planner. `[hypothesis]`
3. **Tasks chosen to vary dependency.** The paper picks tasks at each dependency level (Table 5 and 6). We can do the same for Spanish (§9.3). `[hypothesis]`
4. **A one-by-one reference that is high quality.** The paper says it keeps n small so that parallel effects are not confounded with capacity (§6). For us, the H-001 smoke's one-by-one reference was already low, with 30.9% out-of-dictionary words (the smoke's proxy for broken words) for Fast-dLLM v2 1.5B at τ = 1.0. `[measured: ../../../vault/30-experiments/2026-10-26-h001-smoke.md]` `[hypothesis: with a low reference, a parallel effect is hard to read]`

### 9.2 Fixed vs adaptive count rules for our planners

- **A fixed τ is not an adaptive rule.** §4.3 shows that a threshold can be safe only by becoming one-by-one on some tasks. Our `threshold` planner should be reported as a curve over τ, not as one point. `[hypothesis]`
- **Its safe region depends on the number of candidate positions.** In the paper's Replace Random case, the safe γ rises with n. The Spanish analogue of n is not defined. We should test whether the safe τ depends on the length of the masked span. `[hypothesis]`
- **Our H-001 smoke already shows the conservative regime.** At τ = 0.9, Fast-dLLM v2 averaged 1.15 tokens per step and matched τ = 1.0 on 9 of 10 outputs. `[measured: ../../../vault/30-experiments/2026-10-26-h001-smoke.md]` That is the paper's "conservative threshold" regime, where threshold does almost nothing. The more useful test is at τ = 0.7 or below, where the H-001 smoke shows 1.27 tokens per step and 3 of 10 identical outputs. `[measured: same note]`
- **Oracle for our planners.** We can compute, for each sample, the smallest number of steps that still gives the reference output. That gives an oracle for our own tasks, which would show how much room a planner has. `[hypothesis]`

### 9.3 Adapting ParallelBench's idea to Spanish

The idea is controlled dependency. Each task has a known or estimable dependency between the tokens revealed together. Tasks in Spanish could be built on the same logic.

- **Waiting-line analogue in Spanish.** The paper's list tasks (Copy, Replace Index, Replace Random, Shuffle) work with names. A Spanish list task could use Spanish names or nouns. Replace Index is the zero-dependency control. Replace Random and Shuffle are the dependency probes. `[hypothesis]`
- **Gender and number agreement.** A new probe, not in the paper: the article, noun and adjective must agree in gender and number. Given a noun with fixed gender, the article and the adjective are determined by it. If the article and adjective are revealed in the same step, a product distribution can pick "el" with a feminine adjective. This is a dependency with a known small valid set, similar in logic to the paper's New York example. `[hypothesis]`
- **Word-set sentences (W2S-es).** Four Spanish words, and one sentence that contains them, with easy, medium and hard levels as in the paper. Inclusion accuracy must handle Spanish morphology (for example, "perro" vs "perros"), so it needs lemma matching. `[hypothesis]` Lemma matching needs an extra tool. Ask first (§9.7).
- **Length.** The paper's tasks are 32 to 64 tokens. Our H-001 outputs are 256 tokens. The paper's longer-output results show a capacity collapse. So for Spanish, short-output tasks should come first, and long-output tasks should come only after the reference quality is shown to be high enough. `[hypothesis: from App. D.5]`

### 9.4 Adapting the LanguageTool grammar metric to Spanish

**What we know about the tool.**

- The paper uses `language-tool-python`, version 2.9.4, and reports a binary score: 1 for grammatically correct, 0 otherwise. `[sourced: Kang et al. 2025, §C, References]`
- The current PyPI release is 3.4.0. It is a Python wrapper for LanguageTool, a grammar, style and spell checker. It can run a local LanguageTool Java server or call the public API. `[sourced: PyPI, language-tool-python 3.4.0 description, checked 2026-10-31]` The paper's version and our version differ. Pin one. `[hypothesis]`
- The example in the PyPI documentation runs `LanguageToolPublicAPI("es")`, so the Spanish language code is `es`. `[sourced: PyPI, language-tool-python 3.4.0 description, checked 2026-10-31]`
- The LanguageTool homepage lists Spanish among its main languages. `[sourced: languagetool.org, checked 2026-10-31]`
- Requirements: a local server needs Java 17 or later for LanguageTool 6.6 or later (the default). `[sourced: PyPI, language-tool-python 3.4.0 description]`
- The Match objects have `rule_id`, `category` and `rule_issue_type`, and the API can enable or disable categories, for example "TYPOS" and "GRAMMAR". `[sourced: PyPI, language-tool-python 3.4.0 description]`
- The public API sends the text to an external service. The PyPI page documents request-limit settings for it. I have not checked the public API's terms or rate limits. `[sourced: PyPI description, which mentions request-limit settings; unverified: the service's terms]`

**What we would add.**

1. **Keep the paper's binary score**, so our numbers can be compared with the paper's. `[hypothesis]`
2. **Errors per 100 words**, split by LanguageTool category, so that a 256-token output does not collapse to one bit. `[hypothesis]` The category set must be fixed before running, not chosen after the results.
3. **Check overlap with our broken-word metric.** LanguageTool's spelling categories may overlap with the H-001 dictionary metric (pyspellchecker). We need to measure the overlap on the same outputs before we report either. `[hypothesis]`
4. **Validate the precision of the Spanish rules.** The H-001 smoke's precision check used an LLM annotator (`../../../vault/30-experiments/2026-10-26-h001-smoke.md`). A human sample is still needed before any LanguageTool number is used. `[hypothesis]`

**What the paper's App. G suggests about Spanish.** Its failure examples are repetition ("drinks drinks"), a broken article ("an disrespectful"), and duplicated or misordered words ("the the", "looking carrying"). Our H-001 outputs show the same kinds of break in Spanish ("protebohid", "laación"). Spanish gender and number agreement adds dependencies that the paper's English W2S tasks do not have. `[sourced: Kang et al. 2025, App. G; measured: ../../../vault/30-experiments/2026-10-26-h001-smoke.md; hypothesis: the agreement point]`

### 9.5 Answering "which model generates better Spanish"

The paper's design suggests a protocol that keeps the comparisons separate. Two questions are involved, and they should not be mixed.

**Question A: quality at native decoding.** Each model at its own default decoding: AR models with greedy decoding at one token per step, and each dLLM at its default schedule. Compare quality on the same Spanish prompts, paired by prompt. `[hypothesis]`

**Question B: quality at matched tokens per step.** Each dLLM at 2, 4, 8 tokens per step with top-k and threshold, plotted as in Fig. 7. The AR model's only point is one token per step (its control). `[hypothesis]`

Metrics for both: the paper's binary grammar score; errors per 100 words by category (§9.4); our broken-word rate (H-001); inclusion accuracy on W2S-es; and a blind human rating on a sample. `[hypothesis]`

Two cautions from the paper. First, the reference (one-by-one) quality must be high enough for the parallel effect to be visible (§9.1). Second, a model with a low reference will look bad at every parallelism level, so Question A and Question B can give different answers. `[hypothesis]`

### 9.6 Testing H-001 with the paper's logic

H-001 says: co-revealing several pieces of one Spanish word in the same step breaks the word (`../../../vault/20-hypotheses/H-001-co-reveal-broken-words.md`). The paper gives the theory behind this kind of claim, but not the test.

- **What the theory predicts.** Theorem 1 says the error of a step is the conditional total correlation of the tokens revealed together. So H-001 predicts that the broken-word rate rises with the dependency among co-revealed pieces, and that pieces of one word are strongly dependent. `[hypothesis: the link from the bound on KL divergence to a surface broken-word rate is ours, not the paper's]`
- **A proxy for dependency.** For each pair of co-revealed pieces, the model's conditional probability of the second piece given the first, compared with its marginal, gives a mutual-information proxy. This needs an extra forward pass per pair. The cost has to be checked against the shared 4090. `[hypothesis]`
- **The paper's own warning on fine-tuning.** Fine-tuning fixes C = 0 tasks under parallelism, but not C > 0 tasks (§7.8). So if H-001 holds, a better Spanish model will not remove broken words at the same parallelism. Only a planner that reveals fewer dependent pieces together should. This is a testable prediction, and it fits the preregistration's point that the planner is the lever. `[hypothesis]`
- **What the pilot already does.** The preregistered paired contrast (`../../../vault/20-hypotheses/H-001-co-reveal-broken-words.md`) tests the effect of parallelism, not the mechanism. The paper's theory does not change that. The mechanism still needs the intervention in the preregistration (one-per-word vs random-paced). `[hypothesis: consistent with the preregistration]`

### 9.7 Cheap checks and decisions for the team

Cheap checks (no GPU, no new dependency) `[hypothesis]`:

- Build a Spanish version of the Table 5 and Table 6 dependency labels for our 50 frozen prompts, to see whether our prompts vary in dependency at all.
- Compute the paper's Eq. (3) and Eq. (4) values for our list sizes, as a sanity check for any synthetic Spanish list task.
- Re-read the H-001 smoke outputs and count how many broken words are in the same co-revealed set, using the existing trace.

Ask first (AGENTS.md "Ask first" and "Never" rules) `[hypothesis]`:

- Adding `language-tool-python` as a dependency, and installing a Java runtime.
- Sending model outputs to the LanguageTool public API, which is an external service.
- Running long GPU jobs for the paper's protocol on the shared 4090.
- Any change to the H-001 preregistered metric. The LanguageTool metric would be a secondary metric, declared before running.

---

## 10. Discrepancies and open questions

The following do not close. Each is a question to check against the paper's code or authors, not a finding.

1. **Fig. 2e vs Table 1.** At γ = 0.9 with n = 10, Table 1 predicts 1 for Replace Random, but the plotted value is about 40 (approximate reading); γ = 0.9 is the equality case of Table 1 (see §4.4(e)). The sampling setting for panel (e) is not stated. `[sourced: Kang et al. 2025, Fig. 2e, Table 1]`
2. **The boundary condition for threshold.** §4.2 says "exceeding" γ, while Table 1 writes "γ ≥ (n−1)/n". The equality case is ambiguous. `[sourced: Kang et al. 2025, §4.2, Table 1]`
3. **"8 more output tokens" in §7.** Possibly "8×", since App. E.3 raises the limit from 32 to 256. `[sourced: Kang et al. 2025, §7, App. E.3; hypothesis: the multiplication sign was lost]`
4. **"Fails with Shuffle" for Mercury (§6).** Table 7 gives Mercury 92.0 on Shuffle at n = 15. Fig. 4 suggests the drop happens between n = 15 and n = 20, so "fails" is stronger than the data at n = 15. `[sourced: Kang et al. 2025, §6, Table 7, Fig. 4, approximate reading]`
5. **Sort.** Labelled zero dependency (Table 5), but near 0 for most models at n = 15 (Table 7). Not discussed. `[sourced: Kang et al. 2025, Tables 5, 7]`
6. **Three n settings for Waiting Line.** Fig. 3 (n = 3 to 6), Fig. 4 (n = 5 to 20), and Table 7 (n = 15). The results cannot be compared across them directly. `[sourced: Kang et al. 2025, §6, App. H.1]`
7. **Fig. 7 mixes metrics.** The average over 17 tasks does not say which Text Writing metric it uses. `[sourced: Kang et al. 2025, App. F.2]`
8. **Threshold on the x-axis.** The paper does not define how tokens per step are measured for threshold rules. `[sourced: Kang et al. 2025, Figs. 3, 7]`
9. **Settings for Tables 8 and 9.** It is not stated whether they use n = 15 with 128 tokens, like Table 7, or the zero-shot and 64-token settings of §C. `[sourced: Kang et al. 2025, App. H.1, §C]`
10. **AR decoding setting in Tables 7–9.** Not stated. `[sourced: Kang et al. 2025, App. H.1]`
11. **Infilling tasks.** Not listed in §C. `[sourced: Kang et al. 2025, §C]`
12. **Sudoku sample count.** 108 vs 100 for the others, unexplained. `[sourced: Kang et al. 2025, Table 2]`
13. **Long-output W2S.** "Ten-sentence generation (n = 7)" is ambiguous: n is probably the number of words, which the paper does not say. `[sourced: Kang et al. 2025, App. D.5; hypothesis]`
14. **Hardware and statistics.** No hardware for the main runs, no seeds, no CIs, no number of runs. `[sourced: Kang et al. 2025, §C, App. F.4]`
15. **The grammar tool version.** The paper cites 2.9.4. The current release is 3.4.0, with a different default LanguageTool version. The paper does not give the LanguageTool version or the rule settings it used. `[sourced: Kang et al. 2025, References; PyPI, checked 2026-10-31]`
16. **Figure 25 result.** Not described in the text. `[sourced: Kang et al. 2025, App. E.5]`
17. **Dependency labels.** Table 5 and 6 are qualitative. No C is computed for any ParallelBench task. `[sourced: Kang et al. 2025, Tables 5–6]`
18. **v1 vs v2.** I read v2 only. Numbers may differ from v1. `[observation]`

Open questions for us, to add to `../../../vault/50-maps/open-questions.md` if the team agrees:

- What is the Spanish analogue of n, the number of candidate positions in the threshold safe region (§4.3)?
- Does a Spanish agreement probe (§9.3) show the same zero/bounded/unbounded pattern as the paper's list tasks?
- Does the LanguageTool Spanish rule set agree with a human on our outputs (§9.4)?

---

## 11. Glossary

- **Masked diffusion LM (MDLM).** A language model that starts from a fully masked output and reveals positions over several steps. `[sourced: Kang et al. 2025, §3]`
- **Unmasking (commit).** Revealing a masked position with a fixed token. In standard masked diffusion, it is not revised. `[sourced: Kang et al. 2025, §3]`
- **Tokens per step.** Tokens revealed per forward pass. The paper's speed axis. `[sourced: Kang et al. 2025, Fig. 3]`
- **Conditional independence (within a step).** The assumption that tokens revealed together are independent given the past. `[sourced: Kang et al. 2025, §3]`
- **Factorization error.** The error that comes from sampling a product distribution when the true joint has dependencies. `[sourced: Kang et al. 2025, §3, §4]`
- **Total correlation C(Y|X).** Sum of single-token entropies minus joint entropy, in bits. Zero iff the tokens are independent. `[sourced: Kang et al. 2025, §3]`
- **KL divergence.** A measure of how far one distribution is from another, in bits when using log base 2. `[background, not checked]`
- **Top-k.** Reveal a fixed number k of positions per step. `[sourced: Kang et al. 2025, §3]`
- **Threshold.** Reveal every position whose score exceeds γ, and if none does, reveal the best one. `[sourced: Kang et al. 2025, §3]`
- **Factor-based.** Choose the largest n with (n+1)(1 − c(n)) < f. `[sourced: Kang et al. 2025, App. D.2]`
- **Semi-AR.** Blocks decoded left to right, with any order inside a block. `[sourced: Kang et al. 2025, §3]`
- **Oracle.** Per-sample best threshold chosen with correctness knowledge. An upper bound, not a method. `[sourced: Kang et al. 2025, App. F.2]`
- **Grammar score.** Binary: 1 if the output is grammatically correct by the LanguageTool-based tool, else 0. `[sourced: Kang et al. 2025, §C]`
- **Inclusion accuracy.** 1 if all requested words are present. `[sourced: Kang et al. 2025, §C]`
- **ROUGE-L, BERTScore, BLEU.** Standard text-similarity metrics, used in Text Writing. `[background, not checked]`
- **Medusa.** Extra decoding heads on an AR model that predict several future tokens. `[sourced: Kang et al. 2025, App. I]`
- **ReMDM, RCR.** Training-free remasking samplers. `[sourced: Kang et al. 2025, App. E.4]`
- **SEDD.** A discrete diffusion model with absorbing or uniform noise. `[sourced: Kang et al. 2025, App. E.5]`
- **PrefixCache.** A KV-cache method for dLLMs, from Fast-dLLM. `[sourced: Kang et al. 2025, App. D.3]`
- **LoRA.** Low-rank adapters used for fine-tuning. `[sourced: Kang et al. 2025, App. E.2]`
- **Latin square.** An n×n grid in which each symbol appears once per row and column. `[background, not checked]`

---

## 12. Discussion questions for the team

1. Should our Stage 2 frontier use the paper's exact axis (tokens per step) or our NFE? Are they the same in our harness for threshold rules? `[hypothesis: our harness must count NFE in the decode loop, per AGENTS.md]`
2. Is our `threshold` planner adaptive in the paper's sense, or does it only switch between fully parallel and fully sequential on some inputs? How would we test it?
3. Which Spanish tasks should come first: the W2S analogue, the agreement probe, or both? Which one has a known dependency?
4. Should we report the binary grammar score, errors per 100 words, or both? What is the decision rule?
5. Can we get a one-by-one reference that is high quality for Spanish, using the models we have? If not, which result would we report?
6. Does H-001's mechanism (co-revealed pieces of one word) predict a different effect for a fine-tuned model than for the base model, as the paper's fine-tuning results suggest?
7. Should we ask the team before using the LanguageTool public API, given that it sends the text to an external service?

---

## Verification (what was checked against the PDF)

Checked by agents only. `verified_against_pdf` stays `false` until a human checks it.

- [x] **Full text read.** `pdftotext -layout` of the whole PDF, including Appendices A to I and the references. The text layer shows tables and equations in garbled form, so the tables and equations were checked against page images.
- [x] **Tables read from page images.** Table 1 (p. 6), Table 5 and Table 6 (p. 30; Table 5 was also in the text layer), Tables 7, 8 and 9 (p. 33), and Eq. (5) (p. 5). Bold and underline marks are dropped, since the paper does not define them.
- [x] **Figures viewed as images.** Figs. 1 (p. 2), 2 (p. 6), 3 (p. 7), 4 (p. 8), 5, 6, 7 and 8 (p. 9), and 25 (p. 29), cropped from the PDF and embedded in `figures/` (a second-agent review checked each crop against its caption). Figs. 9–24 and 26–33 are described from captions and text only, not numerically read.
- [x] **Approximate readings.** Every value read off a plot is marked "approximate reading".
- [x] **License.** arXiv non-exclusive distribution license, checked 2026-10-31. Figures 1 to 8 and 25 are reproduced as unchanged crops for private team study only. Remove `figures/` and the embeds before any public release.
- [x] **Arithmetic.** Checked: Fig. 1 values (44.4%, 22.2%); Eq. (3) at n = 2 and n = 3; Eq. (4) at n = 3; the two-per-step formula at n = 4; Eq. (5) at k = n = 3, k = 2 at n = 6 and n = 16; the one-step temperature value at n = 3; the New York KL and C; the safe γ per n.
- [x] **Grammar tool.** PyPI description for `language-tool-python` 3.4.0 (version, Java requirement, Spanish example, categories). LanguageTool homepage (Spanish among main languages). Checked 2026-10-31. The paper's reference is version 2.9.4.
- [x] **Vault and repo paths.** All links in this summary were checked for existence on 2026-10-31.
- [x] **Negative claims.** The paper never mentions "English", "Spanish", seeds, confidence intervals or hardware for the main runs (grep of the text layer). The paper never names "LanguageTool" in its text.
- [ ] **Human review.** Pending.
- [x] **Second-agent review against the PDF.** Done 2026-10-31 (Sonnet, high effort); its fixes were applied.

Verification date: 2026-10-31. Verified by: agent (Claude Code), no human review.
