---
type: paper
status: draft
created: 2026-10-31
updated: 2026-10-31
author: ciro
written_by: claude-code
tags: [paper, summary, dllm, planner, grouping-rule, dilated, adjacency, co-reveal, nfe, h-001]
stage: 2
source: "Luxembourg, Permuter and Nachmani (2026): Plan for Speed: Dilated Scheduling for Masked Diffusion Language Models. arXiv:2506.19037v5 (25 May 2026); ICML 2026, PMLR 306. https://arxiv.org/abs/2506.19037"
arxiv_id: "2506.19037"
verified_against_pdf: false
related: ["[[H-001-co-reveal-broken-words]]", "[[grouping-rule]]", "[[count-rule]]", "[[planner]]", "[[nfe]]", "[[ADR-0001-planner-naming]]", "[[ADR-0007-claims-and-evidence]]", "[[2026-10-26-h001-smoke]]", "[[2026-10-28-ar-laptop-smoke]]", "[[fast-dllm-v2]]", "[[open-questions]]", "[[stage-2-efficient-planners]]"]
---

# Luxembourg et al. (2026): Dilated Unmasking Scheduler (DUS) for masked diffusion LMs

> **No human review yet.** An agent (Claude Code) wrote this summary from a full read of the PDF (24 pages: main body, appendices A to D, and references; arXiv v5). A second agent reviewed it against the PDF (2026-10-31) and its fixes were applied; a human review is still pending. No conclusion here has been checked by a person. Do not cite this summary as a source: cite the paper.

Claim markers used in this note:

- `[sourced: Luxembourg et al. 2026, §x / Fig. y / Table z]`: stated by the paper in that section, figure or table. Values read off a plot are marked `approximate reading`.
- `[measured: link]`: our own measurement, with a link to the experiment note. This summary contains none; no run of ours uses DUS.
- `[hypothesis]`: our interpretation, not verified. Our own arithmetic or our own checks of the paper's formulas are marked `[hypothesis: my calculation]`.

Citation year: 2026, from the version read (arXiv v5, dated 25 May 2026; ICML 2026 proceedings). The first arXiv version is dated 23 June 2025.

Figure captions: the figures in this folder are cropped from the PDF. Their captions are summarised in the text below each figure, not copied.

---

## 1. Record

| Field | Value |
|---|---|
| Title | Plan for Speed: Dilated Scheduling for Masked Diffusion Language Models |
| Authors | Omer Luxembourg, Haim Permuter, Eliya Nachmani (School of Electrical and Computer Engineering, Ben-Gurion University of the Negev) `[sourced: Luxembourg et al. 2026, p. 1]` |
| Version read | arXiv v5, dated 25 May 2026 (PDF header: "arXiv:2506.19037v5 [cs.CL] 25 May 2026"). Proceedings: 43rd International Conference on Machine Learning, Seoul, PMLR 306, 2026 `[sourced: Luxembourg et al. 2026, p. 1 footer]`. |
| Dates | Submitted 23 June 2025 (v1); last revised 25 May 2026 (v5). `[sourced: arXiv abstract page, read via WebFetch on 2026-10-31; a small model summarised the page, so check the dates on the page]` |
| Link | https://arxiv.org/abs/2506.19037. Code: https://github.com/omerlux/DUS `[sourced: Luxembourg et al. 2026, abstract]`. Local PDF: `literature/pdfs/2506.19037-plan-for-speed-dilated-scheduling-for.pdf` (git-ignored). |
| License | **CC BY 4.0.** The arXiv abstract page links "view license" to creativecommons.org/licenses/by/4.0/. Checked 2026-10-31 via WebFetch. The PDF footer says "Copyright 2026 by the author(s)". Figures are reproduced under CC BY 4.0 with attribution. |
| Paper type | Method paper. An inference-only planner (DUS) plus a theory section (entropy-gap argument) and a broad empirical study. `[sourced: Luxembourg et al. 2026, §1 contributions, §5]` |
| Models | LLaDA-Base-8B, LLaDA-Instruct-8B, Dream-Instruct-7B (Dream-Base "performs substantially worse in our setup"), DiffuCoder-Base-7B and DiffuCoder-Instruct-7B. AR references: Llama-3-8B (†) and Qwen-3-8B (‡). `[sourced: Luxembourg et al. 2026, §3.7, Table 1 caption]` |
| Hardware | All experiments on NVIDIA Tesla V100 GPUs `[sourced: §A.3]`. Timing results (Table 10, Table 12, B.6 and B.8) on a single NVIDIA RTX 6000 Ada `[sourced: §B.6, §B.8]`. These two statements conflict; see §7. |
| Benchmarks | Math: GSM8K (1,319 samples, full set), MATH500 (500 samples, described as "cherry-picked" from MATH). Code: HumanEval (164), MBPP (500). General knowledge: BBH (540-sample subset: 20 per 27 subgroups), MMLU-Pro (560-sample subset). Instruction following: IFEval (sample count not stated). `[sourced: §A.3]` |
| Language | English only. No Spanish or other non-English data. |
| Setting | Semi-autoregressive block decoding with block sizes B in {8, 16, 32, 64}; generation length G = 256 (512 for HumanEval and MBPP; 1024 for the IFEval parallelism study). `[sourced: §3.7, §A.3]` |
| Prompting | Few-shot chain-of-thought: GSM8K and MBPP 4-shot, HumanEval 0-shot, MATH500 4-shot, BBH 3-shot, MMLU-Pro 5-shot. `[sourced: §A.3]` |
| Seeds and statistics | Not reported. No seeds, no repeated runs, no confidence intervals in the main tables. `[sourced: absence in §4, Appendix B; checked by reading]` |

---

## 2. The question and why it matters for our project

**The paper's question.** A masked diffusion LM (MDLM) can reveal several positions in one denoiser call. The usual confidence-based planners pick the k most confident masked positions per step. The paper argues that those planners pick *neighbouring* positions together, and that neighbouring tokens are strongly dependent, so revealing them in parallel behaves like a slow, autoregressive decode in disguise `[sourced: Luxembourg et al. 2026, Abstract, §1 p. 1-2]`. The question is whether a deterministic, model-free rule that spreads the revealed positions apart can keep quality while using far fewer denoiser calls `[sourced: §1]`.

**Short answer from the paper.** Yes, under their setup. DUS reduces denoiser calls per block from O(B) to O(log B) with no retraining. Compared with self-confidence planners at the same block size (and the same NFE, by their claim), it raises accuracy, with the largest gains at large blocks. It is still below token-by-token decoding on most cells (see §4.5 for the numbers). The abstract reports up to 5.8× wall-clock speedup over token-by-token decoding; that is Table 12 at B = 32 on GSM8K `[sourced: §1, §4.1, Table 1, Abstract, §B.8]`.

**Why it matters for us.**

1. **H-001 is about co-revealing pieces of one word.** H-001 says that when pieces of the same Spanish word are revealed in one step, the word breaks. DUS never co-reveals *adjacent* positions by construction, which makes it a relative of our `one-per-word` grouping (we have not surveyed other papers, so we do not claim it is the cleanest or the only such rule `[hypothesis]`). The paper also measures how often co-revealed tokens are adjacent (Appendix B.7, Table 11), which is the kind of measurement we would make for H-001 `[sourced: §B.7]`. See [H-001](../../../vault/20-hypotheses/H-001-co-reveal-broken-words.md).
2. **The paper defines planners as count rule times grouping rule, in its own terms.** It separates "how many positions per step" (the schedule) from "which positions" (the spacing). That matches the split in our taxonomy, although the paper does not use our names `[sourced: §3.1, §3.5; hypothesis: that it maps to our split is ours, see §8]`. See [count-rule](../../../vault/10-research/concepts/count-rule.md) and [grouping-rule](../../../vault/10-research/concepts/grouping-rule.md).
3. **A post-filter that can sit on top of any count rule.** Section 4.4 turns the spacing idea into a filter that rejects candidates too close to already-accepted ones, and applies it to adaptive samplers (EB and CB). That is the form we would use if we wanted a grouping rule on top of `threshold` `[sourced: §4.4, Algorithm 1]`.
4. **Our NFE rule.** DUS's speedup is computed from a formula (Eq. 12), not counted in the loop. Our AGENTS.md says to count NFE in the decode loop, never by formula. The paper's Table 1 speedups are the formula's values; Table 12 shows that the measured NFE is lower, most likely because of early stopping (Appendix A.3 says early stop is implemented for all planners; the Table 12 caption does not say so) `[hypothesis]`. See §7, item 2 `[sourced: §3.7, §A.3, Table 12; the AGENTS.md rule is the repo's]`.

**Limits of applicability for us.** English benchmarks; 7-8B models; no Spanish; no word-level measure; no tokenizer analysis. The paper cannot tell us whether spacing helps Spanish word integrity. It can only tell us that spacing helps accuracy on English math, code and reasoning under its protocol `[hypothesis: my reading of the scope of the experiments]`.

---

## 3. Concepts needed to read the paper

### 3.1 Masked diffusion LM, denoiser, planner, state

A masked diffusion LM (MDLM) starts from a sequence where some positions are `[MASK]`. A **denoiser** (a transformer) predicts, for every masked position, a distribution over the vocabulary. The **sampler** then reveals some positions, fills them with sampled tokens, and runs the denoiser again. Repeat until nothing is masked `[sourced: §3.1, §A.2]`.

The paper splits the sampler into two parts `[sourced: §3.1, eq. 1]`:

- The **denoiser** D, with fixed parameters, outputs per-position distributions p(X_i | S_t) for the currently masked positions.
- The **planner** P_t chooses which masked indices I_t to reveal at step t. It may read denoiser outputs (confidences, entropies), but it only chooses *which indices*. The values at those indices are then sampled from the denoiser.

The paper notes that the training objective is a masked cross-entropy ELBO and that at inference the denoiser is fixed, "the only remaining degree of freedom is the planner" `[sourced: §3.1, §A.2]`. This sentence is the core of the paper's framing.

**The state S_t.** S_t is everything the sampler knows at step t, equivalent to the partially masked sequence M_t `[sourced: §3.1]`.

### 3.2 Semi-autoregressive blocks and NFE

Large MDLMs are usually decoded **semi-autoregressively**: the sequence is cut into blocks of B consecutive positions, the blocks are decoded from left to right, and within a block the model runs several denoiser steps before moving on `[sourced: §3.2]`. With G generated tokens there are G/B blocks.

**NFE** (number of function evaluations) is the number of denoiser calls. Token-by-token decoding of G tokens uses G calls. With a block of size B and k positions per step, a block needs B/k calls, so the total is (G/B)(B/k) `[sourced: §3.7; hypothesis: my restatement]`.

### 3.3 Confidence, entropy and the top-k planner

A **self-planner** scores each masked position with the denoiser's own output and picks the best k. Two scores are standard:

- **Confidence**: the maximum probability of the position's distribution, r(i | S_t) = max_x p(x_i | S_t).
- **Entropy**: r(i | S_t) = H(x_i | S_t); lower is more certain.

`top-k` takes the k highest-confidence positions. `threshold` (in the adaptive samplers below) takes every position above a confidence threshold `[sourced: §3.4]`. In our taxonomy, `top-k` and `threshold` are count rules and `co-reveal` is the grouping rule that allows any selected positions to be revealed together `[sourced: ADR-0001; hypothesis: the mapping to the paper's terms]`.

### 3.4 Joint entropy, marginal entropy and the entropy gap

This is the central concept of the paper.

- The **joint** entropy H(X_I) of a set of positions I is the uncertainty about all of them together.
- The **marginal** entropy of a single position is H(X_i).

If the positions were independent, the joint would equal the sum of the marginals. They are not independent in text, and the gap between the two is what goes wrong when we reveal positions in parallel.

**Parallel sampling.** A parallel sampler reveals all positions in I at once, by drawing each one from its own denoiser distribution. This is the product-of-marginals approximation p_par(X_I | S_t) = product over j of p(X_ij | S_t) `[sourced: §3.3]`. Its expected negative log-likelihood is the sum of the marginal entropies, L(I; S_t) = sum over i in I of H(X_i | S_t) (eq. 5) `[sourced: §3.3, eq. 5]`.

**The entropy gap.** The paper defines Δ(I; S_t) = (sum over i in I of H(X_i | S_t)) minus H(X_I | S_t) (eq. 7). It is the amount by which the sum of marginals overcounts the joint uncertainty. Corollary 3.4 states that Δ is nonnegative, and that a parallel step is accurate when Δ is small `[sourced: §3.3, Corollary 3.4]`.

**Worked example (illustrative; my construction, not from the paper).** Two masked positions, 1 and 2, in a toy language:

- Position 1 is "New" or "Los", 50/50.
- Position 2 depends on position 1: "York" if position 1 is "New", "Angeles" if it is "Los".
- The only valid joint pairs are (New, York) and (Los, Angeles), each with probability 1/2.

Then H(X_1) = 1 bit, H(X_2) = 1 bit (marginally "York" and "Angeles" are 50/50), so the sum of marginals is 2 bits. The joint H(X_1, X_2) = 1 bit, so Δ = 1 bit `[hypothesis: my calculation]`.

If both positions are revealed in one step by parallel sampling, the sampler draws each independently. It produces (New, Angeles) or (Los, York), each with probability 1/4, which are the invalid pairs. So half of the parallel draws are invalid `[hypothesis: my calculation]`. Revealing position 1 first, then position 2 given position 1, always gives a valid pair. This is why the gap matters.

**Subword analogue (illustrative, for H-001; not from the paper).** Suppose the model splits "problema" either as "prob"+"lema" or as "pro"+"blema", 50/50. The valid pairs are (prob, lema) and (pro, blema). If both pieces are drawn independently in one step, the invalid pairs (prob, blema) and (pro, lema) appear half the time, giving the broken words "probblema" and "prolema". This is the same mechanism as the toy above, with pieces of one word instead of two words. The paper does not study this case `[hypothesis: my illustration]`.

### 3.5 Mutual information and "fast mixing" (informal)

**Mutual information** I(X; Y) measures how much knowing Y reduces the uncertainty about X. Two positions with high mutual information are strongly dependent.

The theory assumes that the data is a **variable-length Markov chain (VLMC)** with **fast mixing**: a Markov chain whose dependence between distant tokens decays quickly (geometrically). Under that assumption, the mutual information between a token and a block of tokens at distance d decays like C·ρ^d, for constants C and ρ in (0,1) (Lemma 3.6) `[sourced: §3.6, Lemma 3.6, Appendix C.3]`. The paper says that this assumption "serves primarily as an analytical device motivating the dilated design, not a literal claim about all data" `[sourced: §3.6]`. Natural language is not a finite-order Markov chain with fast mixing in any strict sense `[hypothesis]`. Read the theory as a motivation, not as a proof for language.

### 3.6 The DUS schedule (Eq. 8 and Eq. 9)

The core idea is a **coarse-to-fine** order of positions inside a block of size B, with a base a > 1 (default a = 2). The paper defines:

- R = ceil(log_a B) steps per block (eq. 8).
- Step sizes s_t = floor(B / a^t) for t = 1..R (eq. 8).
- At step t, reveal every not-yet-revealed position k such that (k − 1) mod s_t = 0 (eq. 9). Positions are 1-indexed inside the block.

`[sourced: §3.5, eq. 8-9]`. Early steps use large s_t (sparse reveals); later steps use small s_t (fill the gaps).

**Worked example from the paper (B = 8, a = 2).** R = 3, s_1 = 4, s_2 = 2, s_3 = 1 `[sourced: §3.5]`:

- Step 1: positions {1, 5}, because (k − 1) mod 4 = 0.
- Step 2: positions {3, 7}, the positions with (k − 1) mod 2 = 0 that are not yet revealed.
- Step 3: positions {2, 4, 6, 8}, all remaining positions.

I reproduced this schedule with a short script that implements eq. 8 and eq. 9. The output matches the paper's sets for B = 8 `[hypothesis: my calculation, checked against §3.5]`.

**Worked example I computed (B = 16, a = 2).** The same rule gives four steps, R = 4, with step sizes 8, 4, 2, 1:

| Step | Revealed positions (1-indexed) | Number revealed | Smallest gap between revealed positions |
|---|---|---|---|
| 1 | 1, 9 | 2 | 8 |
| 2 | 5, 13 | 2 | 8 |
| 3 | 3, 7, 11, 15 | 4 | 4 |
| 4 | 2, 4, 6, 8, 10, 12, 14, 16 | 8 | 2 |

`[hypothesis: my calculation from eq. 8-9]`. The same simulation gives these step sizes for other block sizes: B = 32 gives sizes 2, 2, 4, 8, 16 (five steps); B = 64 gives 2, 2, 4, 8, 16, 32 (six steps). In every case the last step reveals half of the block, and its positions are at distance 2 from each other.

**Average parallelism.** Eq. 12 and §3.7 state that the average number of calls per block is log2 B, so the average parallelism is B / log2 B `[sourced: §3.7]`. §3.7 item 3 says DUS "unmasks on average k = log2 B tokens in denoiser iteration, across a block", and §A.3 says "the unmasking parameter is set as k = log2 B unless otherwise specified" `[sourced: §3.7 item 3, §A.3]`. These two statements differ; see §7, item 1.

### 3.7 NFE and the speedup formula

**NFE per block** = log2 B, and the total NFE for a generation of length G is NFE = (G/B) · log2 B (eq. 12) `[sourced: §3.7, eq. 12]`.

**Worked example (G = 256, B = 32).** There are 256/32 = 8 blocks. Each block uses log2 32 = 5 calls. Total NFE = 8 × 5 = 40. Token-by-token decoding of 256 tokens uses 256 calls. The nominal speedup is 256 / 40 = 6.4 `[hypothesis: my calculation; matches the 6.4× column of Table 1]`.

The paper's speedup column is B / log2 B, which does not depend on G `[sourced: §4, "relative NFE speedup B/log2 B", originates from eq. 12]`. Its values are 2.7, 4.0, 6.4 and 10.7 for B = 8, 16, 32 and 64 `[sourced: Table 1 header]`. These are nominal values; see §7, item 2.

### 3.8 EB-Sampler and CB-Sampler (literature baselines)

- **EB-Sampler** (entropy-bounded, Ben-Hamu et al. 2025): unmasks the largest set of positions whose cumulative conditional entropy is below a bound γ. The number of positions per step varies with the sample `[sourced: §B.9]`.
- **CB-Sampler** (confidence-bounded, Wu et al. 2025): unmasks every position whose confidence is above a threshold τ `[sourced: §B.9]`.

Both are adaptive: the number of positions per step is not fixed. They are the closest published analogues of our `threshold` count rule. Neither spreads its positions apart. The paper treats them as baselines and as a substrate for its post-filter (§4.4) `[sourced: §2, §4.4]`.

### 3.9 Benchmarks and metrics, briefly

- **GSM8K** (grade-school math word problems), **MATH500** (competition math), **HumanEval** and **MBPP** (Python function generation). Pass@1 is the fraction of problems solved by the first sample `[sourced: §A.3; the definition of pass@1 is standard background]`.
- **BBH** (BIG-Bench Hard) and **MMLU-Pro** (professional multiple choice): few-shot CoT accuracy.
- **IFEval** (instruction following with verifiable constraints): the paper reports a score per prompt `[sourced: §4.3, Fig. 2]`.

---

## 4. Method and results, section by section

### 4.1 §1-§2: why a planner matters, and related work

The introduction frames diffusion LMs as promising for parallel generation and points out that semi-AR block decoding still needs O(B) denoiser calls per block, and that planners "can be shortsighted and prone to error propagation" `[sourced: §1 p. 1-2]`. The related-work section groups prior work into four lines `[sourced: §2]`:

1. Self-planners (confidence, entropy, top-k margin) `[sourced: §2]`. The paper cites Kim et al. 2025 for these. The reference is "Train for the worst, plan for the best: Understanding token ordering in masked diffusions" (arXiv:2502.06768). This is a different paper from the Kim et al. 2025 performance-characterization study in our folder ([summary](../2510.04146-performance-characterization/summary.md)), and we have not read the 2502.06768 paper. `[sourced: Luxembourg et al. 2026, §2 and reference list]`
2. Planning with an external model (P2, Peng et al. 2025), which uses a BERT scorer `[sourced: §2]`.
3. Semi-AR block diffusion (Arriola et al. 2025; Nie et al. 2025b). The paper says it "does not reduce the total number of denoiser passes from O(G) to O(G/B)" `[sourced: §2]`.
4. Non-uniform schedules (JYS, Park et al. 2025), adaptive samplers (EB, CB), and KV caching (FreeCache, Fast-dLLM, dKV-Cache) which the paper says is orthogonal `[sourced: §2, §5]`.

### 4.2 §3.1-§3.4: the planner objective and its surrogate

The paper formalises the planner's ideal objective as the expected joint negative log-likelihood of the revealed set, J(I_t; S_t) (eq. 3), and notes that it equals the joint entropy H(X_{I_t} | S_t) (eq. 4) `[sourced: §3.3, Assumption 3.2]`. The tractable surrogate is the sum of marginal entropies L(I_t; S_t) (eq. 5). Lemma 3.3 bounds the two (eq. 6):

H(X_B | S_1) ≤ sum over t of L(I_t; S_1, X_{I<t}) ≤ sum over i in B of H(X_i | S_1).

The left inequality is tight for token-by-token decoding (every group has one position). The right inequality is tight for full parallel decoding (one group contains the whole block). `[sourced: §3.3, Lemma 3.3]`. The proof is the chain rule plus "conditioning reduces entropy" `[sourced: Appendix C.1]`.

**Corollary 3.4 (gap minimisation).** For a parallel step that reveals I_t, the surrogate is accurate when the gap Δ(I_t; S_t) is small. The paper's design principle is therefore: choose I_t to minimise Δ `[sourced: §3.3, Corollary 3.4, "Design principle"]`. This is the central claim of the paper: a grouping rule should avoid selecting strongly dependent positions in the same step `[sourced: §3.3]`.

**Self-planners and the gap.** The paper says that per-token scores "effectively minimize the parallel-sampling surrogate in (5). However, they do not explicitly control the dependence among indices selected in the same iteration, and thus may incur a large entropy gap when I_t contains strongly coupled (often nearby) positions" `[sourced: §3.4]`.

**What the theory adds.** Lemma 3.5 says that for positions pairwise at distance at least d, the joint entropy is within ε of the sum of marginals, for d larger than some threshold D_ε (eq. 10). Lemma 3.6 is the mutual-information decay used to prove it (Appendix C.3, with the VLMC and fast-mixing assumptions) `[sourced: §3.6, Lemma 3.5-3.6, Appendix C.2-C.3]`.

Two things to notice:

- Lemma 3.5 is an existence statement. It does not give D_ε. It says nothing numeric about distances 2 or 4, which are the distances DUS uses in its later steps `[sourced: §3.6, eq. 10; hypothesis: my reading that the lemma is non-constructive]`.
- The paper itself says the bound is "most informative in the early, coarse iterations", and that in late iterations "we do not claim conditional independence" `[sourced: §3.6, "Late iterations and richer context"]`.

### 4.3 §3.5: DUS as a predefined planner

DUS fixes I_t in advance, from B and a, and ignores the model's outputs (eq. 8-9) `[sourced: §3.5]`. Two features are argued to reduce the gap `[sourced: §3.6, list of two features]`:

1. **Maintained spacing across iterations.** Early steps reveal sparse positions, so the joint entropy is close to the sum of marginals under the fast-mixing assumption.
2. **Coarse-to-fine context.** Later steps fill gaps, and each remaining masked position has revealed neighbours on both sides, which should lower its conditional entropy.

The paper adds an optional **skip** heuristic: positions in I_t whose confidence is below a threshold c are deferred to the next step. The default is c = 0 (no skip). It is ablated in Appendix B.2 (Table 7) `[sourced: §3.5, §B.2]`.

**Important structural point (my reading; also a limit of the Table 11 result).** Because all steps use step sizes ≥ 2 except the last, and the last step reveals positions at distance 2, DUS can never reveal two adjacent positions in one step (for B a power of two, a = 2, and the core schedule with no skip; the skip heuristic and the later-start variant of Tables 6 and 8 merge or defer steps and can put adjacent positions together `[hypothesis: my calculation]`). Eq. 9 also merges the last step into the previous one if it is smaller (|I_R| < |I_{R-1}|); that never happens for B a power of two with a = 2. This is why Table 11 reports 100% isolated tokens for DUS. The result is a property of the schedule, not something the experiment tested `[hypothesis: my calculation from eq. 8-9; see §7, item 10]`.

**Limits stated by the paper.** When long-range dependencies are strong (global constraints in code or poetry), "any parallel unmasking scheme can still sample dependent tokens together", so DUS "should be viewed as a heuristic that trades fewer denoiser evaluations for approximate parallel decisions" `[sourced: §3.6]`.

### 4.4 §3.7: experimental setup and planner list

The paper evaluates five MDLM variants and four planners `[sourced: §3.7]`.

Planners:

1. **Self-confidence (baseline).** At each block, the top-k most confident positions are revealed at each step, with k = log2 B "unless stated otherwise". LLaDA and Dream use maximum probability as confidence; DiffuCoder uses entropy, as in its original paper `[sourced: §3.7 item 1]`.
2. **EB-Sampler and CB-Sampler** (literature baselines), swept over γ and τ (Appendix B.9) `[sourced: §3.7 item 2]`.
3. **DUS**, with average k = log2 B per iteration `[sourced: §3.7 item 3]`.
4. **Adaptive samplers with dilated spacing** (DUS spacing applied as a post-filter on EB or CB, §4.4) `[sourced: §3.7 item 4]`.

**Protocol.** Results report B and the nominal speedup B/log2 B. "Planners are compared at matched B and NFE budget, with their final task scores reported accordingly" `[sourced: §3.7]`. For DiffuCoder baselines the authors disable semi-AR decoding, because DiffuCoder reports results without it `[sourced: §3.7]`. Early stopping ends generation when [EOS] is unmasked and all earlier positions are unmasked `[sourced: §A.3]`.

### 4.5 §4.1: math and code results (Table 1, Figures 1 and 3)

**Table 1, reproduced.** Math (GSM8K, MATH500) and code (HumanEval, MBPP). Accuracy in % for math and pass@1 for code. Column "Base" is the token-by-token baseline (×1). For each block size, "Conf." is self-confidence and "DUS" is DUS. The last column gives the AR reference: Llama-3-8B (†) and Qwen-3-8B (‡). `[sourced: Luxembourg et al. 2026, Table 1, p. 7]`. Values with an asterisk are the authors' own reruns of the token-by-token baseline (the paper's caption). The caption says that DiffuCoder is tested only on the code benchmarks.

| Dataset | Model | Base (×1) | B=8 Conf | B=8 DUS | B=16 Conf | B=16 DUS | B=32 Conf | B=32 DUS | B=64 Conf | B=64 DUS | AR (L† / Q‡) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GSM8K | LLaDA-B | 72.63* | 59.29 | 63.08 | 51.23 | 59.51 | 29.04 | 49.36 | 8.04 | 35.18 | 49.81* / 88.55* |
| GSM8K | LLaDA-I | 80.29* | 69.22 | 73.24 | 61.41 | 70.66 | 38.74 | 65.73 | 18.73 | 57.09 | |
| GSM8K | Dream-I | 77.10* | 61.64 | 65.28 | 53.22 | 56.63 | 27.60 | 44.66 | 17.89 | 32.07 | |
| MATH500 | LLaDA-B | 24.00* | 16.6 | 21.4 | 11.2 | 19.2 | 6.0 | 13.6 | 2.6 | 10.2 | 15.23* / 50.20* |
| MATH500 | LLaDA-I | 28.80* | 21.4 | 23.8 | 15.4 | 22.8 | 10.8 | 19.2 | 8.0 | 14.8 | |
| MATH500 | Dream-I | 37.00* | 22.4 | 27.0 | 15.4 | 19.8 | 7.2 | 13.2 | 4.0 | 11.6 | |
| HumanEval | LLaDA-B | 34.76* | 15.85 | 25.61 | 12.8 | 19.51 | 4.88 | 14.02 | 4.88 | 6.71 | 36.59* / 61.59* |
| HumanEval | LLaDA-I | 39.02* | 21.95 | 28.05 | 14.02 | 23.17 | 9.76 | 10.37 | 10.98 | 11.59 | |
| HumanEval | Dream-I | 57.90 | 8.54 | 14.63 | 5.49 | 11.59 | 6.71 | 6.71 | 6.10 | 9.15 | |
| HumanEval | DiffuCoder-B | 67.10 | 17.07 | 28.66 | 6.71 | 38.41 | 2.44 | 21.95 | 0.61 | 6.10 | |
| HumanEval | DiffuCoder-I | 72.00 | 7.93 | 22.56 | 14.02 | 20.12 | 13.41 | 12.80 | 11.59 | 8.54 | |
| MBPP | LLaDA-B | 38.0* | 19.8 | 30.4 | 12.8 | 31.6 | 8.2 | 22.6 | 3.4 | 14.4 | 48.4* / 65.4* |
| MBPP | LLaDA-I | 39.4* | 25.4 | 33.6 | 17.6 | 31.8 | 14.0 | 23.2 | 11.4 | 18.6 | |
| MBPP | Dream-I | 56.2 | 32.8 | 45.0 | 23.8 | 40.8 | 16.4 | 26.6 | 11.8 | 22.2 | |
| MBPP | DiffuCoder-B | 74.2 | 29.2 | 48.6 | 17.4 | 43.0 | 10.2 | 27.4 | 3.4 | 17.2 | |
| MBPP | DiffuCoder-I | 75.1 | 31.8 | 46.4 | 25.6 | 43.6 | 21.0 | 26.6 | 13.0 | 18.2 | |

Abbreviations: B = LLaDA-Base, I = Instruct. Bold in the paper marks the better planner per cell; the markdown above does not show bold. The table was read from the page image and checked against the text extraction; a few cells could still be misread, so verify before quoting one.

**What the paper says about Table 1** `[sourced: §4.1]`:

- "DUS matches or improves the self-confidence baseline, reaching up to 40% gains on math and up to 20% on code, while using less NFE than token-by-token inference."
- "At the same NFE budget, DUS improves performance by up to 27% over the self-confidence baseline" (§4.3 and §5).
- The paper also notes that on code, LLaDA-Base and DiffuCoder-Base can outperform their Instruct versions under DUS, the opposite of the self-confidence result.

**Our check of these claims against Table 1 (`[hypothesis: my calculation]`).** DUS beats self-confidence in 61 of 64 (dataset, model, B) cells. The three non-improvements are: DiffuCoder-I HumanEval at B=32 (12.80 vs 13.41), DiffuCoder-I HumanEval at B=64 (8.54 vs 11.59), and a tie for Dream-I HumanEval at B=32 (6.71 both). The largest absolute gains are +38.4 points (GSM8K LLaDA-I, B=64), +31.7 (HumanEval DiffuCoder-B, B=16), and +27.1 (GSM8K LLaDA-B, B=64). The largest relative gain on math is about 4.4× (GSM8K LLaDA-B, B=64). So the phrases "up to 40% gains on math" and "up to 20% on code" do not match Table 1 under any single unit. "Up to 27%" matches the absolute gain on GSM8K LLaDA-B at B=64 only. See §7, item 7.

**Speed-quality curves (Figure 1a, approximate readings).** The figure plots accuracy against speedup, with the token-by-token point (star) and the AR reference (dashed line).

![Figure 1. DUS planner (a) speed-quality trade-off, and (b, c) a GSM8K chain-of-thought example](figures/fig1-dus-speed-quality-and-cot.png)

*Figure 1 from Luxembourg et al. 2026, arXiv 2506.19037, CC BY 4.0. Cropped from the PDF, content unchanged.*

- **(a), left.** Two rows: GSM8K (top) and MBPP (bottom); three columns for LLaDA-Base-8B, LLaDA-Instruct-8B and Dream-Instruct-7B. Blue: self-confidence. Orange: DUS. Speedups are 2.7×, 4.0×, 6.4× and 10.7×, plus the token-by-token point at 1.0×. The dashed grey line is the AR LLaMA3-8B reference. Approximate reading: at 10.7× on GSM8K, self-confidence is near 8 for LLaDA-Base, and DUS is near 35. The caption mentions MATH500 and HumanEval too, but the figure shows only GSM8K and MBPP `[sourced: Fig. 1 caption; the figure content read by us]`.
- **(b) and (c), right.** A GSM8K problem with B = 32 and a 6.4× speedup. The text is coloured by the iteration at which each token was revealed (blue is early, orange is late). (b) DUS produces a full reasoning trace and the final answer 50 (the correct answer, since 150 miles over 3 hours is 50 mph). (c) Self-confidence produces a short, wrong chain and the answer 30. The paper uses this to argue that self-confidence "truncates its chain-of-thought prematurely" `[sourced: Fig. 1 caption; the arithmetic check is ours: hypothesis: my calculation]`. One example is an illustration, not a measurement.

**Speed-quality by dataset (Figure 3, approximate readings).** The same comparison across datasets, with three models (LLaDA-Base-8B, LLaDA-Instruct-8B and Dream-Instruct-7B; DiffuCoder is not plotted, although §B.5 says "all tested models").

![Figure 3. Speed-quality trade-off on GSM8K, HumanEval and MBPP by block size, for self-confidence (solid) and DUS (dashed)](figures/fig3-speed-quality-by-dataset.png)

*Figure 3 from Luxembourg et al. 2026, arXiv 2506.19037, CC BY 4.0. Cropped from the PDF, content unchanged.*

- Three panels (GSM8K, HumanEval, MBPP). The x-axis is speedup (2.7×, 4.0×, 6.4×, 10.7×). Solid lines with squares are self-confidence and dashed lines with triangles are DUS. Colours: LLaDA-Base (blue), LLaDA-Instruct (green), Dream-Instruct (orange).
- On GSM8K the DUS curves sit above the self-confidence curves at every speedup. At 10.7× the LLaDA-Instruct DUS point is near 57, and the self-confidence point is near 19 `[approximate reading]`.
- On HumanEval the gap narrows at high speedups, and for LLaDA-Base at 6.4× self-confidence is near 5 while DUS is near 14, and at 10.7× both are near 5 to 7 pass@1 `[approximate reading]`. Table 1 gives the exact numbers (LLaDA-B: self-confidence 4.88 and DUS 14.02 at B=32, which is 6.4×; 4.88 and 6.71 at B=64, which is 10.7×).
- The paper's wording: "GSM8K shows a steady decline ... whereas the code benchmarks exhibit less smooth trends" `[sourced: §B.5]`.

### 4.6 §4.2: general knowledge (Table 2)

**Table 2, reproduced.** BBH and MMLU-Pro, few-shot CoT. Accuracy in %. Base is the token-by-token baseline. Values with an asterisk are reruns. AR column as in Table 1 `[sourced: Luxembourg et al. 2026, Table 2, p. 7]`.

| Dataset | Model | Base (×1) | B=8 Conf | B=8 DUS | B=16 Conf | B=16 DUS | B=32 Conf | B=32 DUS | B=64 Conf | B=64 DUS | AR (L† / Q‡) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BBH | LLaDA-B | 44.26* | 41.67 | 43.33 | 40.93 | 41.48 | 35.93 | 40.56 | 26.67 | 38.52 | 52.59* / 59.63* |
| BBH | LLaDA-I | 53.89* | 51.48 | 51.67 | 47.59 | 50.37 | 44.26 | 50.93 | 41.67 | 50.37 | |
| BBH | Dream-I | 58.15* | 55.93 | 54.81 | 50.93 | 53.52 | 47.04 | 50.56 | 36.30 | 37.41 | |
| MMLU-Pro | LLaDA-B | 39.82* | 36.07 | 41.96 | 32.14 | 37.32 | 24.11 | 32.50 | 16.07 | 30.36 | 37.86* / 52.68* |
| MMLU-Pro | LLaDA-I | 40.89* | 34.46 | 35.89 | 25.71 | 34.64 | 31.07 | 34.64 | 16.07 | 32.68 | |
| MMLU-Pro | Dream-I | 50.89* | 46.43 | 48.04 | 36.96 | 47.32 | 27.50 | 48.39 | 13.75 | 39.64 | |

**What the paper says** `[sourced: §4.2]`: "DUS consistently outperforms self-confidence at matched speedups (BBH: +1-5%; MMLU-Pro: +5-9%)". **Our check** `[hypothesis: my calculation]`: the BBH gains are −1.1 (Dream-I, B=8) to +11.9 (LLaDA-B, B=64). The MMLU-Pro gains are +1.4 (LLaDA-I, B=8) to +25.9 (Dream-I, B=64). The "+1-5%" and "+5-9%" ranges hold only for some cells, so the stated ranges do not describe the table. Dream-I at B=8 is a case where DUS is lower than self-confidence, so "consistently" does not hold either.

The paper says gains are smaller than for math and code. In Table 2 the largest gains are at B=64, where self-confidence collapses (for example, Dream-I MMLU-Pro 13.75 for self-confidence, 39.64 for DUS).

### 4.7 §4.3: planner parallelism, IFEval, and practical notes

**Power of spreading (Table 3).** The paper separates two effects: the schedule (fixed k each step, or incremental small-then-large k) and the planner (self-confidence or random). The experiment uses GSM8K (first 300 samples, G = 256), LLaDA-Base and LLaDA-Instruct, B in {16, 32} `[sourced: §4.3, Table 3]`.

| Model | Block | Conf. fixed | Conf. inc. | Random fixed | Random inc. | DUS (inc.) |
|---|---|---|---|---|---|---|
| Base | 16 | 55.00 | 49.33 | 24.67 | 43.67 | 61.33 |
| Base | 32 | 30.67 | 25.00 | 10.00 | 39.00 | 48.33 |
| Instruct | 16 | 62.33 | 47.67 | 40.00 | 61.33 | 71.67 |
| Instruct | 32 | 39.67 | 23.67 | 23.33 | 53.67 | 66.67 |

`[sourced: Luxembourg et al. 2026, Table 3, p. 9]`. Accuracy in %. Column headers as in the paper (inc. = incremental, dilated-incremental schedule).

The paper's reading: "DUS performs best overall. For self-confidence, fixed-k slightly outperforms dilated-incremental ... For random planners, dilated-incremental recovers much of the fixed-k accuracy loss and can even surpass fixed-k self-confidence" `[sourced: §4.3]`. Our checks: DUS is the best column in all four rows. The "slightly" for self-confidence is a 5.7-point gap for Base (B=16 and B=32), but 14.7 points (B=16) and 16.0 points (B=32) for Instruct. Reading the columns as controls `[hypothesis: our reading of the §4.3 argument]`: Random-inc against Random-fixed isolates the schedule effect, and DUS against Random-inc isolates the position effect (for Instruct B = 32: 23.33, 53.67, 66.67). The "can even surpass" holds at B=32 for both models, but not at B=16 (Random inc. 43.67 against Conf. fixed 55.00 for Base; 61.33 against 62.33 for Instruct) `[hypothesis: my calculation]`. This table is the basis for our `random-paced` control in H-001 (§8).

**Guaranteed speedups on IFEval (Figure 2, approximate readings).** IFEval score (higher is better) against NFE until the first <EOS>, for CB-Sampler (blue), EB-Sampler (orange) and DUS (green), on three models. Generation length 1024. The star is token-by-token decoding `[sourced: §4.3, Fig. 2]`.

![Figure 2. IFEval score against NFE for CB-Sampler, EB-Sampler and DUS on LLaDA-Base-8B, LLaDA-Instruct-8B and Dream-Instruct-7B](figures/fig2-ifeval-vs-nfe.png)

*Figure 2 from Luxembourg et al. 2026, arXiv 2506.19037, CC BY 4.0. Cropped from the PDF, content unchanged.*

- The CB curve varies τ over {0.5, 0.6, 0.7, 0.9} and EB varies γ over {0.01, 0.1, 1, 2, 4}; DUS varies B over {8, 16, 32, 64}. The caption gives these grids, and Appendix B.9 gives different ones (see §7, item 12) `[sourced: Fig. 2 caption, §B.9]`.
- LLaDA-Base-8B: DUS reaches a score near 36 at about 60 NFE, with token-by-token near 36 at about 280 NFE. That is roughly 4-5× fewer calls `[approximate reading]`. The paper says "DUS reaches near-token-by-token accuracy at 3-4× fewer NFE" `[sourced: §4.3]`.
- Dream-Instruct-7B: the DUS point at about 80 NFE is near 45, above the token-by-token star near 37 at about 170 NFE `[approximate reading]`. The paper does not comment on this; the IFEval sample size is not stated, and the figure is a single run.
- The caption also reports that "Llama-3-8B achieves score of 15.23 with 356 NFEs on average, and Qwen-3-8B achieves 41.73 with 577 NFEs" `[sourced: Fig. 2 caption]`. Table 1 gives 15.23 as the MATH500 value for Llama-3-8B; the IFEval value is probably a copy error, but we cannot say so from the paper (§7, item 11).

**Practical considerations (§4.3, last paragraph).** DUS works best at moderate block sizes (B = 16 to 32). Very small blocks limit DUS because there are only ceil(log2 8) = 3 levels. Larger blocks (B = 64 and above) "require predicting more tokens from sparser within-block context" and increase the entropy gap `[sourced: §4.3]`. Single-block DUS (B = G) reaches about 28× speedup, and the wall-clock results are in B.3 and B.8 `[sourced: §4.3]`.

### 4.8 §4.4: dilated spacing as a drop-in filter (Table 4, Eq. 13, Algorithm 1, Figure 6)

**The idea.** Adaptive samplers (EB, CB) choose how many positions to reveal, but "place no constraint on where those tokens are (except the semi-AR block constraint)" `[sourced: §4.4]`. The post-filter adds such a constraint without changing the scores or the count rule. Given the candidates I at a step, sorted by score (highest first), each candidate i is accepted if it is at least `gap` positions away from every already-accepted position, and rejected otherwise. Rejected positions stay masked and the scheduler reconsiders them at the next step `[sourced: §4.4]`.

**The gap (eq. 13).** gap = max(1, floor(M_rem · g_0 / B)), where M_rem = B − |U_t| is the number of still-masked positions in the block and g_0 is an initial gap `[sourced: §4.4, eq. 13]`. When the block is fully masked, gap = g_0. As the block fills, the gap shrinks towards 1 and the filter stops. The paper's Algorithm 1 implements this (Appendix B.10) `[sourced: §B.10, Algorithm 1]`.

**Worked example (illustrative, B = 8, g_0 = 4).** Suppose the scheduler proposes positions 3, 4 and 7, in that score order, with all 8 positions masked. Then gap = floor(8 · 4 / 8) = 4.

- Position 3 is accepted (nothing accepted yet).
- Position 4 is at distance |4 − 3| = 1 < 4, so it is rejected and stays masked.
- Position 7 is at distance |7 − 3| = 4 ≥ 4, so it is accepted.

The step reveals {3, 7} `[hypothesis: my illustration, following Algorithm 1]`.

**Table 4, reproduced.** A dilated spacing post-filter on EB (γ = 2) and CB (τ = 0.5), B = 32, g_0 = 8. Each cell is Acc / NFE `[sourced: Luxembourg et al. 2026, Table 4, p. 9]`.

| Model | Dataset | EB (γ=2) off | EB + spacing | CB (τ=0.5) off | CB + spacing |
|---|---|---|---|---|---|
| LLaDA-Inst. | HumanEval | 24.4 / 35 | 37.8 / 59 | 22.6 / 22 | 34.8 / 42 |
| LLaDA-Inst. | MATH500 | 24.8 / 47 | 27.8 / 81 | 18.4 / 37 | 28.2 / 62 |
| LLaDA-Inst. | IFEval | 63.7 / 91 | 65.2 / 132 | 59.7 / 83 | 63.8 / 120 |
| Dream-Inst. | HumanEval | 7.9 / 55 | 9.8 / 101 | 12.8 / 42 | 14.6 / 70 |
| Dream-Inst. | MATH500 | 26.8 / 47 | 33.6 / 84 | 23.8 / 39 | 31.4 / 69 |
| Dream-Inst. | IFEval | 46.6 / 87 | 49.0 / 121 | 43.8 / 80 | 47.1 / 108 |

**What the paper says** `[sourced: §4.4, Table 4 caption]`: "Spacing improves accuracy in all cases, with gains of up to +13.4% for EB on HumanEval and +12.2% for CB on HumanEval." These are point gains, and Table 4 confirms all twelve cells improve.

**What the table also shows** `[hypothesis: my calculation]`: NFE rises with the filter, by +35% to +91% across the twelve cells (for example, LLaDA-Inst. HumanEval EB 35 to 59; CB 22 to 42). The paper's conclusion says the filter improves accuracy "at matched or modestly higher NFE" `[sourced: §5]`. An increase of 35-91% is not "modest", and the comparison in Table 4 is not at matched NFE. Appendix B.10 says that "the post-filter generally requires equal or slightly more denoiser iterations" and that "in most cases this additional NFE translates into higher accuracy" `[sourced: §B.10]`. The fair comparison is accuracy against NFE as curves, which Figure 6 gives.

**Figure 6 (approximate readings).** EB and CB with and without the filter, on LLaDA-Instruct-8B and Dream-Instruct-7B, for HumanEval, MATH500 and IFEval at B = 32. Colour shade is the base parameter (γ for EB, τ for CB), lighter to darker as the value increases. A larger γ is a more aggressive EB setting, but a larger τ is a more conservative CB setting, so the lightest CB line (τ = 0.3) is the most aggressive. Marker size is g_0 (off, 4, 8, 16). Each line is one scheduler parameter setting with the filter applied at each g_0 `[sourced: Fig. 6 caption]`.

![Figure 6. EB and CB samplers with and without the dilated spacing post-filter, on LLaDA-Instruct-8B and Dream-Instruct-7B, for HumanEval, MATH500 and IFEval](figures/fig6-eb-cb-with-dilated-postfilter.png)

*Figure 6 from Luxembourg et al. 2026, arXiv 2506.19037, CC BY 4.0. Cropped from the PDF, content unchanged.*

- **Top row (LLaDA-Instruct).** For HumanEval, spacing helps most where the base setting is aggressive. CB τ = 0.5 goes from about 22 pass@1 at about 22 NFE (no spacing) to about 34-36 at about 40-65 NFE (g0 = 8 and 16). CB τ = 0.3 goes from about 6 at about 17 NFE to about 22-30. CB τ = 0.7 is already near 36 at about 28 NFE without spacing, and spacing adds little there (about 35-38 at 40-70 NFE). The paper's claim is that spacing moves the curves up at a given NFE `[approximate reading]`.
- **Bottom row (Dream-Instruct).** For HumanEval the spaced points are near 13-16, and the unspaced ones near 5-9 at low NFE. For MATH500 and IFEval the gains are smaller and the curves overlap more `[approximate reading]`.
- The paper says that "for every (model, dataset) at least one g_0 improves both accuracy and NFE for EB and CB" `[sourced: §4.4]`. This is a claim about the best g_0 for each setting, which the figure does not show directly.

### 4.9 §3.6, §4.3 and §B.7: the adjacency measurement (Table 11, Figure 4)

This is the part of the paper closest to H-001.

**The measurement.** For each generation, the authors extract the positions revealed at every denoiser iteration, and compute (i) the average pairwise distance between simultaneously revealed tokens inside the block, and (ii) the fraction of revealed tokens that are "isolated", meaning no other token revealed in the same step is adjacent to them `[sourced: §B.7]`. The measurement is at the **token** level, not the word level. It uses LLaDA-8B-Base, MATH500 and HumanEval, B in {16, 32}, 150 samples per row. Planners: DUS, self-confidence (SC), EB (γ = 1.0), CB (τ = 0.7) `[sourced: §B.7, Table 11 caption]`.

**Table 11, reproduced.** Left block: average pairwise distance (in token positions) between co-decoded tokens. Right block: % of isolated tokens (no adjacent co-decoded token). `[sourced: Luxembourg et al. 2026, Table 11, p. 15]`.

| Dataset | B | DUS dist. | SC dist. | EB dist. | CB dist. | DUS % isolated | SC % isolated | EB % isolated | CB % isolated |
|---|---|---|---|---|---|---|---|---|---|
| MATH500 | 16 | 6.22 | 3.00 | 3.49 | 4.47 | 100 | 51.0 | 64.8 | 70.7 |
| MATH500 | 32 | 9.62 | 4.13 | 4.74 | 7.13 | 100 | 49.8 | 66.0 | 71.1 |
| HumanEval | 16 | 6.22 | 2.81 | 4.37 | 4.71 | 100 | 49.0 | 62.0 | 70.1 |
| HumanEval | 32 | 11.59 | 3.71 | 6.39 | 8.63 | 100 | 42.1 | 66.2 | 70.0 |

**What the paper says** `[sourced: §B.7]`:

- "DUS attains 2-3× wider average spacing than every alternative and isolates essentially all co-decoded tokens."
- "SC clusters most aggressively, with 49-58% of co-decoded tokens lying adjacent to another co-decoded token."
- The clustering arises because "neighboring masked tokens often share similar context and therefore similar conditional entropy or confidence".

**Our checks** `[hypothesis: my calculation from Table 11]`:

- The "49-58% adjacent" figure is for self-confidence only. Its range from Table 11 is 49.0% to 57.9% (100 minus the isolated share).
- EB is about 34-38% adjacent and CB about 29-30% adjacent (100 minus their isolated shares).
- The width ratio DUS / SC is 2.07, 2.33, 2.21 and 3.12. The ratio DUS / EB is 1.42 to 2.03, and DUS / CB is 1.32 to 1.39. So "2-3× wider than every alternative" holds against self-confidence only. Against EB and CB the ratio is about 1.3 to 2.0.
- "100% isolated" is a structural property of the schedule (§4.3, Structural point), so it is not evidence about the planner's quality.
- The DUS distance column is also fixed by the schedule. The mean over all pairs revealed in the same step (eq. 8-9, a = 2) is 6.22 for B = 16 and 11.59 for B = 32 `[hypothesis: my calculation]`. That reproduces three of the four DUS cells (6.22, 6.22, 11.59). The MATH500 B = 32 cell (9.62) does not match, and the paper does not say why (early stop or truncated blocks are possible; unknown).

**Figure 4 (single-block illustration).** The paper shows how three rules pick positions on one block at B = 16: entropy with incremental k (left), entropy with fixed k (centre), and DUS (right). The rows are the iterations.

![Figure 4. Token selection on a single block of 16 positions: entropy with incremental k, entropy with fixed k, and DUS](figures/fig4-token-selection-single-block.png)

*Figure 4 from Luxembourg et al. 2026, arXiv 2506.19037, CC BY 4.0. Cropped from the PDF, content unchanged.*

- The x-axis is the position in the block, 0 to 15. The y-axis is entropy in bits. Blue bars are masked positions; coloured bars are the positions selected at that step (red, orange, green); grey bars are unmasked positions; the shading marks the selected positions.
- The left and centre columns (entropy-based) select positions that sit close together within a step. The paper's caption says they "greedily select low-entropy tokens, leading to spatial clustering and persistent uncertainty in remaining tokens" `[sourced: Fig. 4 caption]`. We did not count the arrows exactly.
- The right column (DUS) spreads the first selected positions across the block. Its first step selects positions near 0 and 8 `[approximate reading]`.
- The rows are labelled "Step 0, Step 1, Step 3, Step 4 (done)": step 2 is not shown. The DUS column's k values (2, 2, 8) match the iteration sizes of the B = 16 schedule in 0-indexed form (sizes 2, 2, 4, 8, with the third iteration skipped). `[hypothesis: my reading, checked against the simulation in §3.6]`.

### 4.10 §B.8: wall-clock throughput (Table 12) and per-step costs (Table 10)

**Table 12, reproduced.** End-to-end wall-clock on a single RTX 6000 Ada, LLaDA-8B-Base, GSM8K, G = 256. Median per-sample wall-clock over 105 samples after 5 warm-up runs. NFE is the empirical value (the caption does not say whether early stopping is included; §A.3 says early stop is implemented for all planners). Speedup is relative to token-by-token, which here is run with B=256, one block for the whole generation. `[sourced: Luxembourg et al. 2026, Table 12, p. 16]`

| Method | Config | Median (ms) | NFE | Speedup | GSM8K (%) |
|---|---|---|---|---|---|
| Llama-3-8B (AR) | - | 35,144 | 257 | 0.69× | 49.81 |
| Token-by-token | B=256 | 24,280 | 124 | 1× | 72.63 |
| Self-confidence | B=16 | 5,783 | 32.9 | 4.2× | 51.23 |
| DUS | B=16 | 6,314 | 32.8 | 3.9× | 59.51 |
| DUS | B=32 | 4,182 | 22.8 | 5.8× | 49.36 |
| EB (γ=1.0) | B=16 | 8,577 | 43.3 | 2.8× | 71.72 |
| CB (τ=0.7) | B=16 | 7,088 | 38.3 | 3.4× | 72.02 |

What the paper says: "The model forward pass dominates per-step cost (≈ 99%), so wall-clock tracks NFE." At B = 16, DUS "achieves a 3.9× wall-clock speedup over token-by-token decoding while reaching 59.51% accuracy on GSM8K; at B = 32, the speedup grows to 5.8× at 49.36%. ... LLaDA-8B with DUS (B = 16) is 5.6× faster than the autoregressive Llama-3-8B baseline" `[sourced: §B.8, Table 12]`.

**Our notes** `[hypothesis: my calculations]`:

- The speedups in Table 12 are ratios of medians, and they agree with the ratios of the columns (for example, 24,280 / 6,314 = 3.85).
- Token-by-token uses 124 NFE, not 256. The stopping rule (early EOS) most likely shortens the generation `[hypothesis]`; the nominal formula assumes all G positions are generated. So the NFE column and the nominal speedup in Table 1 are measured on different bases.
- The AR baseline's implementation is not described (cache, engine, precision, batch size, base or instruct). Its 0.69× speed is lower than token-by-token LLaDA, which suggests a slow AR implementation, but the paper does not say so. The "5.6× faster than Llama-3-8B" claim therefore depends on an unstated AR setup.
- Wall-clock here is batch size 1 (a single sample; the paper does not say so explicitly, but it reports per-sample medians `[hypothesis]`).
- At B = 16 the two planners have the same NFE (32.9 and 32.8) and similar time (5,783 ms self-confidence, 6,314 ms DUS), so DUS has no wall-clock advantage over self-confidence there. Its advantage is accuracy (59.51 against 51.23). EB (γ = 1.0) and CB (τ = 0.7) keep 71.72 and 72.02, close to token-by-token 72.63, at 2.8x and 3.4x, while DUS B = 16 gives 59.51 at 3.9x `[hypothesis: my reading of Table 12; one model, one dataset]`.
- The AR row has NFE 257, so it appears to decode all 256 tokens, while LLaDA token-by-token averages 124 NFE. The "5.6x faster than Llama-3-8B" comparison may therefore set a full-length AR decode against diffusion runs with early stop `[hypothesis]`.

**Table 10, reproduced.** Per-step runtime breakdown for LLaDA-8B-Base on the RTX 6000 Ada, in milliseconds `[sourced: Table 10, p. 14]`. The header says "Steps log2(B)".

| Block size B | Steps (header: log2 B) | Model forward (ms) | DUS (ms) | Conf calc (ms) | CB sel (ms) | Entr calc (ms) | EB sel (ms) |
|---|---|---|---|---|---|---|---|
| 8 | 4 | 247.34 | 0.0002 | 1.1630 | 0.1524 | 1.2643 | 0.1009 |
| 16 | 5 | 247.34 | 0.0002 | 1.1656 | 0.2775 | 1.3289 | 0.1089 |
| 32 | 6 | 247.34 | 0.0002 | 1.1698 | 0.4307 | 1.4720 | 0.1259 |
| 64 | 7 | 247.34 | 0.0003 | 1.2578 | 0.7213 | 2.0095 | 0.0902 |

**Our notes** `[hypothesis: my calculations]`:

- The "Steps" column is log2 B + 1 (4, 5, 6, 7 for B = 8 to 64), while §3.7 gives log2 B iterations per block (3 to 6). We do not know which the paper means (§7, item 5).
- The model forward is 98.9% of the step cost at B = 8 (247.34 ms against 1.16 + 0.15 + 1.26 + 0.10 ms of sampler work), consistent with the paper's "≈ 99%".
- The model forward time is identical for every B, which is what one would expect from a fixed forward cost per step, but the paper does not say whether it is the mean over many steps or one measurement.
- Table 10 and Table 12 do not reproduce each other: multiplying the per-step forward time by the NFE in Table 12 gives 8,137 ms for self-confidence B=16 against a measured median of 5,783 ms (ratio 0.71), and 30,670 ms for token-by-token against 24,280 ms (ratio 0.79). The two may use different prompts or lengths. We cannot tell from the paper (§7, item 6).

### 4.11 §B.9: adaptive scheduler comparison (Figure 5)

The paper compares DUS (B in {8, 16, 32, 64}) with EB (γ in {4.0, 1.0, 0.1, 0.01}) and CB (τ in {0.5, 0.7, 0.9}) across five models and four benchmarks, plotting accuracy against empirical NFE. "DUS sits at the lowest-NFE end of every panel, providing the most aggressive speedup at the cost of some accuracy; EB-Sampler and CB-Sampler reach higher accuracy at higher NFE, with task-dependent ordering" `[sourced: §B.9]`.

![Figure 5. Accuracy against empirical NFE for DUS, EB-Sampler and CB-Sampler on five MDLMs and four benchmarks](figures/fig5-dus-vs-eb-cb-accuracy-vs-nfe.png)

*Figure 5 from Luxembourg et al. 2026, arXiv 2506.19037, CC BY 4.0. Cropped from the PDF, content unchanged.*

- Rows: LLaDA-Base-8B, LLaDA-Instruct-8B, Dream-Instruct-7B, DiffuCoder-Base-7B, DiffuCoder-Instruct-7B. Columns: GSM8K, MATH500, HumanEval, MBPP (DiffuCoder rows are code only). Green: DUS; orange: EB; blue: CB. Parameter extremes are labelled next to their markers.
- In most panels the green DUS curve lies at lower NFE than the EB and CB curves. At a matched NFE the DUS points are usually below the EB and CB curves, not above them. Example: DiffuCoder-Instruct on HumanEval, where DUS at B = 8 reaches about 22 at about 90 NFE, and EB at about 90 NFE is about 35 `[approximate reading]`. The pattern has exceptions: on Dream-Instruct HumanEval, DUS (about 7-15 across 10-70 NFE) lies above EB (about 5-8) and close to CB (about 13-15 at 40-90 NFE) `[approximate reading]`.
- This is the paper's own evidence that DUS is not the best accuracy at a matched NFE. The paper's "outperforms" claims are against self-confidence (Table 1), not against EB or CB.

### 4.12 Appendix B: other ablations (Tables 5-9)

- **Table 5 (notation).** Defines nblocks = G/B, NFE = nblocks · NFE_block, NFE_block = B/k (k is the average number of positions per call), and a speedup factor. The text extraction of the speedup row is garbled, so we record only the definitions. NFE_block = B/k uses one k for every planner, whereas §3.7 gives log2 B as the DUS NFE per block (see §7, item 1). `[sourced: §A.3, Table 5; text extraction, verify on the page-12 image]`
- **§B.1 and Table 6: block size under a fixed budget.** A total NFE of 32 for G = 256 (an 8× budget), using DUS with a higher starting iteration t_0 > 1. GSM8K first 300 samples.

| Block size | 8 | 16 | 32 |
|---|---|---|---|
| Avg NFEs per block | 1 | 2 | 4 |
| LLaDA-Base score (%) | 13.33 | 11.00 | 32.33 |
| LLaDA-Instruct score (%) | 12.00 | 16.00 | 56.67 |

  `[sourced: Luxembourg et al. 2026, Table 6, p. 13]`. The text says "a monotonic increase in performance with B", but the Base row is not monotonic (13.33, then 11.00, then 32.33). The Instruct row is monotonic. The text's "2.4×" and "4.7×" ratios follow from the table's endpoints (32.33/13.33 and 56.67/12.00).

- **§B.2 and Table 7: skip threshold.** Skip threshold c in {0.0, 0.1, 0.3, 0.5}; cells are Acc / NFE (MATH500 with B=16, HumanEval with B=32, G=512).

| Model | Dataset | c = 0.0 | c = 0.1 | c = 0.3 | c = 0.5 |
|---|---|---|---|---|---|
| LLaDA-Base | MATH500 | 16.8 / 36 | 17.0 / 37 | 17.2 / 39 | 17.6 / 42 |
| LLaDA-Base | HumanEval | 9.8 / 43 | 9.8 / 37 | 12.8 / 31 | 11.6 / 37 |
| LLaDA-Inst | MATH500 | 21.0 / 38 | 21.2 / 38 | 20.6 / 40 | 20.6 / 46 |
| LLaDA-Inst | HumanEval | 13.4 / 26 | 14.0 / 25 | 9.2 / 23 | 15.2 / 34 |

  `[sourced: Luxembourg et al. 2026, Table 7, p. 13]`. The caption says "c = 0 recovers standard DUS (matches Tables 1–2)". It does not match: see §7, item 3.

- **§B.3 and Table 8: single block (B = G).** The whole generation is one dilated block: the caption gives 8 to 9 calls for G = 256 (about 28× speedup) and 10 to 11 calls for G = 512 (about 51×). The formula gives ceil(log2 G) = 8 for G = 256 and 9 for G = 512; the speedups ×28 and ×51 correspond to 9 and 10 calls `[hypothesis: my calculation]`. Accuracy (%) by skip threshold c in {0.0, 0.15, 0.3, 0.45}:

| Model | Dataset | c = 0.0 | c = 0.15 | c = 0.3 | c = 0.45 | Speedup |
|---|---|---|---|---|---|---|
| LLaDA-Base | MATH500 | 8.2 | 6.4 | 7.0 | 4.4 | ×28 |
| LLaDA-Base | GSM8K | 12.5 | 15.9 | 17.4 | 16.8 | ×28 |
| LLaDA-Base | HumanEval | 9.8 | 8.5 | 11.0 | 9.8 | ×51 |
| LLaDA-Inst | MATH500 | 17.2 | 11.8 | 10.4 | 7.8 | ×28 |
| LLaDA-Inst | GSM8K | 42.3 | 41.9 | 37.9 | 33.1 | ×28 |
| LLaDA-Inst | HumanEval | 14.6 | 14.6 | 16.5 | 14.6 | ×51 |

  `[sourced: Table 8, p. 13]`. Single-block DUS keeps non-trivial accuracy (42.3% on GSM8K for LLaDA-Instruct at about 28×). Compared with token-by-token LLaDA-Instruct on GSM8K (80.29 in Table 1), this is a large loss; the paper presents it as a regime, not a recommendation.

- **§B.4 and Table 9: other parameters.** Dilation base a in {3, 4} and base skip = 2, against the default a = 2, base skip = 1, on LLaDA-Base at B in {16, 32}. Cells are Acc / NFE.

| Dataset | B | Default (a=2, skip=1) | a = 3 | a = 4 | base skip = 2 |
|---|---|---|---|---|---|
| MATH500 | 16 | 19.2 / 64 | 6.4 / 22 | 4.4 / 22 | 6.0 / 48 |
| MATH500 | 32 | 13.6 / 40 | 6.2 / 17 | 4.0 / 20 | 7.8 / 32 |
| GSM8K | 16 | 59.5 / 64 | 26.3 / 23 | 29.3 / 32 | 38.7 / 48 |
| GSM8K | 32 | 49.4 / 40 | 26.6 / 19 | 23.2 / 24 | 33.4 / 32 |

  `[sourced: Table 9, p. 13]`. The default column matches the B = 16 and B = 32 DUS numbers in Table 1 (19.2 and 13.6 for MATH500, 59.5 and 49.4 for GSM8K). The default NFE (64 at B = 16, 40 at B = 32) equals the nominal formula for G = 256; see §7, item 2.

- **§B.10, Algorithm 1 and Figure 6.** Pseudocode for the post-filter (in §4.8 above) and the full sweep: g_0 in {off, 4, 8, 16}, EB γ in {1, 2, 4}, CB τ in {0.3, 0.5, 0.7}, two Instruct models, three datasets. The paper notes: "performance is not strictly monotone in g_0, with occasional regressions on Dream-Instruct CB" `[sourced: §B.10]`.

- **§B.5 and §B.6.** Speed-quality by dataset (Figure 3, §4.5 above) and the runtime breakdown (Table 10, §4.10 above).

- **Appendix D (qualitative trajectories).** Full generated answers, for LLaDA-8B-Instruct on MATH500, GSM8K, HumanEval, MBPP and MMLU-Pro Biology, under DUS (B = 32, 64) and a "fixed block scheduler" (B = 32, 64). The step counts and generation lengths for each example are printed. These are single examples, chosen by the authors, and they are not a measurement `[sourced: Appendix D intro, p. 19-24]`. We did not read every example in full, because they are long generated texts. The examples are useful for seeing what a broken or cut-short generation looks like under each schedule.

- **Appendix A.1 (LLM use).** The authors state that an LLM was used for "minor editing of draft text" only `[sourced: §A.1]`.

---

## 5. The paper's conclusions (as stated)

The paper's conclusions `[sourced: §5]`:

- DUS "consistently outperforms the traditional denoiser-confidence planner, improving downstream task accuracy by up to 27% on challenging math and code benchmarks, while simultaneously reducing the number of denoising iterations by an order of magnitude." (The "27%" is the paper's wording; see §7, item 7.)
- "Unlike typical speed-quality trade-offs, our method both accelerates inference and enhances output quality." This comparison is against self-confidence at the same B, not against token-by-token decoding; token-by-token is still more accurate on most benchmarks in Table 1 (for example, LLaDA-Base GSM8K: 72.63 token-by-token, 59.51 at B = 16, 49.36 at B = 32).
- The dilated spacing principle is "complementary to per-token adaptive samplers": as a post-filter on EB and CB it improves their accuracy "at matched or modestly higher NFE".
- DUS is "orthogonal to KV-caching for diffusion models", which reduces per-step cost without altering the unmasking schedule.

---

## 6. Limitations

### 6.1 Limitations stated by the paper

`[sourced: §3.5, §3.6, §4.3, §4.4, §B.2, §A.3, §B.8]`

- **Non-adaptive.** DUS does not look at the model's outputs when choosing positions. The paper's own comparisons show that adaptive samplers (EB, CB) reach higher accuracy at higher NFE on most tasks (§4.4, §B.9).
- **Semi-AR.** DUS is applied inside semi-AR blocks. The block order is still left to right. Single-block DUS (B = G) is an extreme case with large accuracy losses (Table 8).
- **Token-level, not word-level.** The spacing is measured in token positions. The theory and the metric are both about tokens. Nothing in the paper is about words, and nothing about the tokenizer's pieces of one word.
- **Lemma 3.5 is non-constructive.** It does not give a distance threshold. Its assumptions (VLMC, fast mixing) are "an analytical device", not "a literal claim about all data" (§3.6).
- **Late steps are not covered by the theory.** "In this regime, nearby tokens can be strongly dependent and we do not claim conditional independence" (§3.6).
- **Strong long-range dependencies.** In code or poetry with global constraints, "any parallel unmasking scheme can still sample dependent tokens together" (§3.6).
- **Block size interacts with quality.** Very small blocks limit DUS (only 3 levels at B = 8); large blocks increase the gap (§4.3).
- **Skip threshold is task-dependent.** "Optimal c is therefore task-dependent" (§B.2).
- **Sample sizes and noise.** Tables 3 and 6 use the first 300 GSM8K samples; the sample sizes for Tables 7 to 9 are not stated. The adjacency study uses 150 samples per row (Table 11). MATH500 uses 500 samples that the paper calls "cherry-picked" (§A.3). No seeds, no repeated runs, no confidence intervals. A single HumanEval problem is 1/164 = 0.61 points, so differences of one or two points are within a few problems.
- **Non-English.** English only.

### 6.2 Limitations we see (our reading, not measured)

`[hypothesis]` throughout:

- **Unit of analysis.** The adjacency measure in Table 11 counts token neighbours, not words. A word split into three or more pieces can still have its pieces co-revealed at distance 2 (see §8).
- **The theory's assumptions do not hold for Spanish pieces.** A Spanish word split into two pieces is a strongly dependent pair by construction (the second piece is partly determined by the first). That is the case the theory treats as "dependent", so DUS's distance argument is most relevant where H-001 is about, and least tested.
- **Comparison base.** The main accuracy claims are against self-confidence at the same B. Against EB and CB at matched NFE, Figure 5 suggests DUS is usually not ahead. We have no matched-NFE comparison of DUS against adaptive samplers with the same tokens per step.
- **Speed.** The paper's wall-clock numbers are for one model, one dataset (GSM8K), one GPU, batch size 1 as far as we can tell. We have no information on batching, which matters for the batching critique (Peng et al. 2025) cited in GitHub issue #12.
- **NFE accounting.** The table's NFE columns mix nominal and measured values (§7, item 2). Anyone reproducing DUS must count calls in the loop.
- **Model coverage.** Five models, all 7-8B and all trained on English or code. We cannot say what happens with a Spanish-specialised or smaller model.

---

## 7. Discrepancies and open questions

Each item lists what the paper says, what the paper's own numbers say, and what remains open. Items are ordered by importance for our project. None of them is resolved by this summary.

1. **The value of k is not consistent.** §3.7 states that DUS's average parallelism is k = B / log2 B (since NFE_block = log2 B). Other places say the same planners run "k = log2 B": §3.7 item 1 (self-confidence "k = log2 B, unless stated otherwise"), §3.7 item 3 (DUS "unmasks on average k = log2 B tokens"), §A.3 ("the unmasking parameter is set as k = log2 B unless otherwise specified") and §4.3. These coincide only at B = 4 and B = 16, where B / log2 B = log2 B. Table 5 defines NFE_block = B/k with one k for every planner, which fits the self-confidence reading. So the self-confidence baseline at B = 8, 32 and 64 would use a different NFE per block from DUS, if the paper's formulas are right: under k = log2 B, self-confidence uses B / log2 B calls per block (2.67, 6.4 and 10.7), while DUS uses 3, 5 and 6. This would make the comparison in Table 1 unmatched at B = 8, 32 and 64. Table 12 measures matched NFE only at B = 16 (32.9 for self-confidence against 32.8 for DUS). **Partial evidence from Appendix D `[sourced: Appendix D step counts; hypothesis: my calculation]`:** the paper prints the step count and generated length for each qualitative example. For the "Fixed" (self-confidence) runs at B = 32, steps divided by number of blocks is 5 every time (15 steps for 72 tokens = 3 blocks; 10 for 44 = 2; 10 for 53 = 2; 35 for 198 = 7; 40 for 256 = 8). At B = 64 it is 6 (24 steps for 253 tokens = 4 blocks; 6 steps for 1 block in the other four examples). That is log2 B steps per block, the same as DUS (for example 15 steps for 96 tokens = 3 blocks at B = 32). So the baseline may well be NFE-matched at B = 32 and 64, and "k = log2 B" in the text may really mean log2 B calls per block (k = B / log2 B tokens per step). Table 5's last row, as printed on page 12, reads "NFE / NFE_block = B / k" under "NFE speedup factor compared to token-by-token", which is not self-consistent. The paper stays inconsistent, and the examples are single runs, so this is evidence, not proof. **Open question:** confirm in the code (github.com/omerlux/DUS) which k the baseline uses, especially at B = 8.

2. **Table 1 speedups are nominal; measured NFE differs.** The speedup columns (2.7, 4, 6.4, 10.7) are B / log2 B from the formula (§3.7, §4). The NFE values the paper measures differ: token-by-token has 124 NFE in Table 12, not 256 (early stopping); DUS at B = 16 has 32.8 NFE in Table 12, against 64 in Table 9 for the same model, dataset and block size (GSM8K, LLaDA-Base, B = 16; accuracy 59.51 in Table 12 and 59.5 in Table 9; 64 is the nominal formula for G = 256). The paper itself says DUS is "often beating the nominal (G/B) log B budget" (§4.3). The stopping rule changes the NFE, so nominal and measured speedups are not interchangeable. Our repo rule says to count NFE in the loop, never by formula; any DUS comparison of ours must report counted NFE and early stop.

3. **Table 7 does not match Tables 1 and 9, though its caption says it does.** The caption says c = 0 "matches Tables 1–2". The c = 0 cell for LLaDA-Base MATH500 at B = 16 is 16.8 / 36 in Table 7, but 19.2 / 64 in Table 9 (default) and 19.2 (DUS) in Table 1. The c = 0 cell for LLaDA-Base HumanEval at B = 32 is 9.8 / 43 in Table 7 and 14.02 in Table 1. The LLaDA-Instruct MATH500 c = 0 cell is 21.0 in Table 7 and 22.8 in Table 1. The LLaDA-Instruct HumanEval c = 0 cell is 13.4 in Table 7 and 10.37 in Table 1. Either the configurations differ (the caption gives B = 16 and B = 32 with G = 256 and 512), or one table is wrong. The paper does not say.

4. **Table 6 is not monotonic for Base.** The text says "a monotonic increase in performance with B" (§B.1). The Base row is 13.33 (B = 8), 11.00 (B = 16), 32.33 (B = 32). Instruct is monotonic. The claim holds for Instruct only.

5. **Table 10 "Steps log2(B)" column.** The header says log2 B, but the values are 4, 5, 6, 7 for B = 8, 16, 32, 64, which is log2 B + 1. §3.7 says NFE_block = log2 B (3 to 6). Which is the number of steps? The paper does not say.

6. **Table 10 and Table 12 do not reproduce each other.** Per-step forward (247.34 ms) times the NFE of Table 12 gives 8,137 ms for self-confidence B = 16 (median 5,783 ms) and 30,670 ms for token-by-token (median 24,280 ms) `[hypothesis: my calculation]`. Possible reasons: different prompt lengths, the per-step time being a mean over a different set of steps, or the early-stop NFE differing from the per-step timing run. Not resolved by the paper.

7. **Headline gains do not match Table 1 under one definition.**
   - The paper says "up to 40% gains on math and up to 20% on code" (§4.1). From Table 1, the largest absolute gains are +38.4 points on math (GSM8K LLaDA-I, B = 64) and +31.7 on code (HumanEval DiffuCoder-B, B = 16). The largest relative gain on math is about 4.4× (GSM8K LLaDA-B, B = 64). "20% on code" does not match any cell.
   - The paper says "up to 27%" (§4.3, §5). The absolute gain of 27.1 points on GSM8K LLaDA-B at B = 64 matches this, but the largest absolute gain in Table 1 is 38.4. The paper does not say which subset or unit is meant.
   - The paper says DUS "matches or improves" self-confidence (§4.1) and "consistently outperforms" it (§5). Table 1 has two exceptions (DiffuCoder-I HumanEval at B = 32 and B = 64) and one tie. Table 2 has one exception (Dream-I BBH at B = 8, −1.1 points).

8. **Table 2 ranges do not match the text.** The text says "BBH: +1–5%; MMLU-Pro: +5–9%" (§4.2). Table 2's gains are −1.1 to +11.9 points (BBH) and +1.4 to +25.9 points (MMLU-Pro). The stated ranges hold for B ≤ 16 on some rows, but not for the table as a whole. The paper does not say which subset the ranges refer to.

9. **Table 4 is not at matched NFE, and the text says it nearly is.** The conclusion says the post-filter improves accuracy "at matched or modestly higher NFE" (§5). The NFE in Table 4 rises by 35% to 91% (§4.8 above). Matched-NFE curves appear only in Figure 6, which is approximate and not tabulated.

10. **"100% isolated" for DUS is a structural property.** Under eq. 8 and eq. 9 with a = 2, no two positions revealed in the same step are adjacent (the minimum gap is at least 2 at every step). Table 11's 100% is therefore not an independent finding. The paper's claim that the spacing "validates the schedule's spacing guarantee" (§B.7) should be read with this in mind.

11. **Figure 2 caption.** The caption gives Llama-3-8B an IFEval score of 15.23, which is the same number Table 1 gives for Llama-3-8B on MATH500. It may be a copy error. We cannot say so from the paper `[hypothesis]`.

12. **EB and CB grids differ between places.** Figure 2's caption gives CB τ in {0.5, 0.6, 0.7, 0.9} and EB γ in {0.01, 0.1, 1, 2, 4}. §B.9 gives CB τ in {0.5, 0.7, 0.9} and EB γ in {4.0, 1.0, 0.1, 0.01}. §4.2 says "we sweep γ and τ (Appendix B.9)". Minor, but it affects which points are comparable across figures.

13. **Hardware statements conflict.** §A.3: "All experiments were conducted on NVIDIA Tesla V100 GPUs." §B.6 and §B.8: all timings on an RTX 6000 Ada. Probably both are true (V100 for accuracy, RTX 6000 Ada for timing), but the paper does not say so.

14. **DiffuCoder baselines may use a different protocol.** §3.7 says only: "for DiffuCoder baselines (without DUS) we disable semi-AR inference". The paper does not say whether this covers the Conf. columns at B = 8 to 64 (which would then have no block structure) or only the ×1 column. It also does not say that DUS runs semi-AR (our inference: DUS needs blocks) `[hypothesis]`. The DiffuCoder code rows of Table 1 may therefore not compare like with like.

15. **Mixed sources in the ×1 column.** Table 1 marks reruns with an asterisk (∗). Some ×1 numbers are not starred: Dream-I HumanEval (57.90), and all DiffuCoder ×1 values. The text does not say where these came from. The DiffuCoder authors' own reported numbers may be the source, but the paper does not say so.

16. **The AR baseline is not described.** Table 1, Table 2 and Table 12 include Llama-3-8B (and Qwen-3-8B) with no description of the decoding setup: KV cache, engine, precision, batch size, base or instruct. Table 12's AR wall-clock (0.69× of token-by-token) and the "5.6× faster" claim depend on this setup. Our AR baselines must be specified more tightly than this (the team's issue #12 asks for the same).

17. **Table 3 wording.** "Slightly" is used for a 5.7-point gap (55.00 against 49.33), and "can even surpass" holds only at B = 32 (§4.7 above).

18. **The theory is for a VLMC with fast mixing.** The theory assumes a finite-order Markov chain with fast mixing. The paper says this is an "analytical device". Lemma 3.5 is an existence statement with no threshold D_ε, so it gives no guidance for the distances DUS actually uses (2, 4, 8). The paper's empirical results are the evidence, not the theory.

19. **§3.6 "equal or higher accuracy" is not backed by Appendix B.7.** §3.6 says DUS attains 2-3x wider spacing "while achieving equal or higher accuracy on HumanEval and MATH500 (Appendix B.7)". B.7 and Table 11 report no accuracy. Against self-confidence at equal B the claim fits Table 1. Against EB and CB, Fig. 5 (approximate reading, LLaDA-Base, HumanEval and MATH500) shows them above DUS at their NFE. So it holds only against self-confidence `[hypothesis: my reading of Fig. 5]`.

20. **§4.4 vs §B.10.** §4.4 says "at least one g0 improves both accuracy and NFE", while §B.10 says the filter needs "equal or slightly more" iterations at the same (γ, τ). These are only compatible if the comparison is across different base parameters `[hypothesis]`.

---

## 8. Implications for our project [hypothesis]

Everything in this section is our interpretation, not a result of ours. No DUS run has been done.

### 8.1 Where DUS sits in our taxonomy

Our taxonomy (ADR-0001, provisional) is: planner = count rule × grouping rule. Count rules: `top-k`, `threshold`, `factor`. Grouping rules: `co-reveal`, `one-per-word`, `word-serial`, `word-gated`, `random-paced` `[sourced: ADR-0001; the taxonomy is ours]`.

DUS fits this split as follows (`[hypothesis]`):

- **Count rule.** Not `top-k` (k is not fixed; it is the schedule's step size) and not `threshold` (the count does not depend on confidence). Its count is a predefined schedule, fixed by B and a, that starts with small steps and ends with a large one. We do not have a name for this count rule. A candidate name for team discussion is `schedule`; we do not propose adopting it.
- **Grouping rule.** It forbids two positions at distance 1 in one step, and nothing else. That is a token-level, distance-based grouping. It is not one of our five grouping rules. A candidate name is `dilated` or `non-adjacent`. Again, a proposal for discussion, not a decision. Any new grouping name requires a team agreement (ADR-0001 is provisional; a new ADR is for the team to decide, not for us).
- **The post-filter (§4.4).** This is closer to a grouping rule that can sit on top of any count rule. It takes the scheduler's candidates in score order and rejects those within `gap` of an accepted one. Applied to `threshold`, it is the most transferable piece of the paper for us.

### 8.2 DUS against one-per-word, precisely

The two rules differ in both directions (`[hypothesis: my comparison]`):

| Case in one step | DUS (dilated, distance ≥ 2) | `one-per-word` (identity-based) |
|---|---|---|
| Two pieces of one word at distance 1 (adjacent pieces) | Forbidden | Forbidden |
| Two pieces of one word at distance 2 (for example, the first and third piece of a three-piece word) | Allowed in the last step of a block | Forbidden |
| Last piece of word A next to first piece of word B (distance 1, different words) | Forbidden | Allowed |
| Pieces of two different words at distance ≥ 2 | Allowed | Allowed |

So DUS does not guarantee that each word has at most one piece per step. `one-per-word` does not guarantee that co-revealed positions are non-adjacent. Neither is a superset of the other. Our H-001 question is about the first column of the "same word" row (pieces of one word), so `one-per-word` is the rule that matches H-001; DUS is a different test of the same mechanism, and its treatment of distance-2 same-word pairs is exactly where it could differ.

### 8.3 A word-level version of DUS

A word-level version would apply the same filter with a word-based test in place of the distance test. Algorithm 1 accepts a candidate if its distance to every accepted candidate is at least the gap. A word-level variant would accept a candidate if its word is not already represented among the accepted candidates (that is `one-per-word` as a post-filter), and could combine both tests: "not in an accepted word and not adjacent to an accepted position". This last variant would be the strictest rule of the three (`[hypothesis: my design]`). Each variant changes the NFE, because rejected positions stay masked (as in Table 4), so the comparison must be made at matched counted NFE or as curves.

### 8.4 What this suggests for H-001 [hypothesis]

The H-001 pre-registration (draft, 2026-10-26) compares each co-reveal cell with its reference cell (same model, prompt and seed, at lower parallelism), and says that the mechanism test needs the intervention `one-per-word` against `random-paced` (see [H-001](../../../vault/20-hypotheses/H-001-co-reveal-broken-words.md)). DUS suggests one additional arm, which separates "adjacent" from "same word":

- **Hold the count rule fixed.** For example `threshold` at one τ, or `top-k` with the same tokens per step. Compare at matched tokens per step, with NFE counted in the loop.
- **Four grouping arms.** `co-reveal` (no constraint), `one-per-word` (identity-based), a **DUS-style token-gap filter** (Algorithm 1, with gap ≥ 2 or the eq. 13 schedule), and `random-paced` (random grouping at the same rhythm).
- **Measure at two levels.** Broken-word rate per the H-001 metric (`broken_words`, token and type level, as already defined), and the Table 11-style adjacency and same-word co-reveal rates at word level. The second measure matters: a DUS-style filter can remove adjacent co-reveals and still leave same-word pairs at distance 2.

**Predictions as patterns, not results** `[hypothesis]`:

- If same-word co-reveal is the mechanism (the H-001 claim), then `co-reveal` has the highest broken-word rate, `one-per-word` and `random-paced` are lowest, and the DUS-style filter sits between them, in proportion to how much same-word co-reveal it leaves in place. Its residual same-word co-reveal rate should predict its residual broken-word rate.
- If the breakage comes from parallelism per se (more tokens per step, no matter which), then the DUS-style filter and `co-reveal` both break words, and `random-paced` at the same rhythm breaks words too. In that case the mechanism is not piece identity, and H-001 as written is wrong, or at least incomplete.
- If adjacency is the mechanism (a proxy for dependence), the DUS-style filter removes most of the effect, even though it does not separate same-word pairs from different-word pairs at distance ≥ 2.

**The matched-compute caveat.** The DUS-style filter raises NFE (Table 4 shows +35% to +91%). Compare at matched counted NFE, or plot broken-word rate against NFE as curves, as Figure 6 does. Otherwise a filter that adds calls would look better for trivial reasons.

**The sample-size caveat.** H-001's smoke test had 10 prompts and one seed ([2026-10-26-h001-smoke](../../../vault/30-experiments/2026-10-26-h001-smoke.md)). The paper's own numbers have no CIs and small n. Any DUS-style arm must be powered by the pre-registered design (50 prompts), not by the paper's sample sizes.

### 8.5 Where this paper does not help us

- **It does not measure Spanish, or any word-level outcome.** The paper cannot tell us whether spacing reduces broken words.
- **It does not test planners on the models we use.** Our models include Qwen3-0.6B-MDLM and Fast-dLLM v2 (1.5B and 7B) (see [qwen3-0.6b-mdlm](../../../vault/10-research/models/qwen3-0.6b-mdlm.md) and [fast-dllm-v2](../../../vault/10-research/models/fast-dllm-v2.md)). The paper uses LLaDA, Dream and DiffuCoder.
- **Its AR comparison is not usable as-is.** The AR setup is not described (§7, item 16). The team's protocol (issue #12) asks for AR baselines with a stated engine, cache, batch size and speculative decoding status. DUS's Table 12 cannot be used as an AR reference.
- **Its speed claims are for batch size 1 on one GPU.** Relevant to the batching concern in issue #12 and the open question about `threshold` under batching (see [open-questions](../../../vault/50-maps/open-questions.md)).

---

## 9. Glossary

- **Adjacent (co-decoded) tokens.** Two positions at distance 1 in the sequence that are revealed in the same step (Table 11) `[sourced: §B.7]`.
- **AR (autoregressive).** A model that generates one token at a time, left to right; here Llama-3-8B and Qwen-3-8B as references `[sourced: Table 1]`.
- **Block size (B).** The number of consecutive positions decoded together in semi-AR decoding `[sourced: §3.2]`.
- **Confidence (self-confidence planner).** The maximum probability the denoiser assigns to a masked position `[sourced: §3.4]`.
- **CB-Sampler.** Reveal every masked position whose confidence exceeds a threshold τ (Wu et al. 2025) `[sourced: §B.9]`.
- **Co-reveal.** Revealing several positions in one step. Our term for H-001's mechanism; the paper's word is "parallel unmasking" or "co-decoded" `[hypothesis: our mapping]`.
- **Coarse-to-fine.** The DUS ordering: early steps reveal sparse positions, later steps fill the gaps `[sourced: §3.5]`.
- **Denoiser.** The transformer that predicts token distributions for the masked positions `[sourced: §3.1]`.
- **DUS (Dilated Unmasking Scheduler).** The deterministic, model-free planner of this paper `[sourced: Abstract]`.
- **EB-Sampler.** Entropy-bounded sampler: reveal the largest set of positions whose cumulative entropy is below γ (Ben-Hamu et al. 2025) `[sourced: §B.9]`.
- **Entropy gap Δ.** The sum of marginal entropies minus the joint entropy of a set of positions (eq. 7) `[sourced: §3.3]`.
- **Fast mixing.** A Markov chain whose dependence between distant tokens decays quickly `[sourced: §3.6, Assumption C.1]`.
- **Grouping rule.** In our taxonomy, the rule for which positions may be revealed together `[sourced: ADR-0001]`.
- **IFEval.** Instruction-following benchmark with verifiable constraints `[sourced: §4.3]`.
- **Joint entropy H(X_I).** The uncertainty about a set of positions taken together `[sourced: §3.3]`.
- **Marginal entropy H(X_i).** The uncertainty about one position alone `[sourced: §3.3]`.
- **MDLM (masked diffusion LM).** A language model trained to fill in masked tokens, decoded by repeated unmasking `[sourced: §3.1]`.
- **Mutual information I(X; Y).** How much one variable tells about another; high MI means strong dependence `[sourced: §3.6]`.
- **NFE (number of function evaluations).** The number of denoiser calls (forward passes) `[sourced: §3.7]`.
- **One-per-word.** Our grouping rule: at most one piece of a word per step (ADR-0001) `[sourced: ADR-0001]`.
- **Parallel sampling.** Drawing all revealed positions independently from their marginals `[sourced: §3.3]`.
- **Pass@1.** The fraction of problems solved by the first sample (code) `[sourced: §A.3]`.
- **Planner.** The rule that chooses which masked positions to reveal `[sourced: §3.1]`.
- **Post-filter (dilated spacing).** Algorithm 1: reject candidates too close to already-accepted ones, applied on top of EB or CB `[sourced: §4.4, Algorithm 1]`.
- **Random-paced.** Our placebo grouping rule: same rhythm, random positions (ADR-0001) `[sourced: ADR-0001]`.
- **Semi-AR (semi-autoregressive).** Blocks decoded left to right, positions inside a block decoded in parallel `[sourced: §3.2]`.
- **Skip threshold c.** Defers positions whose confidence is below c (Appendix B.2) `[sourced: §3.5, §B.2]`.
- **Token-by-token.** One position per step; the paper's ×1 baseline `[sourced: §4.1]`.
- **VLMC (variable-length Markov chain).** A Markov model whose context length varies; the paper's theoretical setting `[sourced: §3.6]`.

---

## 10. Discussion questions for the team

1. Is the H-001 mechanism about piece identity (same word) or about adjacency (distance 1)? What design would separate the two, given that DUS's rule and `one-per-word` differ in both directions (§8.2)?
2. Should our `one-per-word` rule forbid same-word pieces at any distance within a step, or only adjacent ones? What does the answer change in the DUS comparison?
3. Would a DUS-style post-filter on top of `threshold` be worth adding as a grouping rule, given that it raises NFE (Table 4)? How would we report its cost?
4. The paper's self-confidence baseline uses k = log2 B, which does not match the DUS NFE at most block sizes (§7, item 1). Should we verify this with the authors or the code before we use Table 1 as a reference?
5. Which NFE do we report for the Stage 2 frontier: the nominal formula or the counted calls (with early stop)? The paper shows that the two differ (§7, item 2).
6. The paper's word-level question is not asked. Should H-001's metric also record same-word co-reveal rates (the Table 11 analogue at word level), so that DUS-style results could be compared with ours?
7. Is a Spanish word split into several pieces a case where the fast-mixing assumption fails? If so, does that predict DUS to be weaker on Spanish than on English math and code, or stronger?

---

## Verification (what was checked against the PDF)

Checked by agents only. `verified_against_pdf` stays `false` until a human checks it.

- [x] Mechanism (§3, Eq. 1-14, Lemma 3.3-3.6, Corollary 3.4, Algorithm 1): read from the full text extraction and the page images where the text was ambiguous (the extraction garbled some math glyphs; the cleaned text was checked against the PDF pages).
- [x] Schedule (Eq. 8-9): reproduced by a short script; it matches the paper's B = 8 example. The B = 16, 32 and 64 schedules are our computation.
- [x] Table 1: transcribed from the page-7 image. Checked against the text extraction. Some cells could still be misread; verify before quoting one.
- [x] Table 2: transcribed from the text extraction (page 7). Gains checked with a script. Not re-read from the image.
- [x] Table 3, Table 4: transcribed from the text extraction (page 9). Not re-read from the image. NFE increases computed by a script.
- [x] Table 6, 7, 8, 9: Table 6 and 7 re-read from the page-13 image. Table 8 and 9 also checked against the same page image.
- [x] Table 10: re-read from the page-14 image (the "Steps" column is log2 B + 1).
- [x] Table 11: re-read from the page-15 image. The ratios and isolated/adjacency percentages are our calculation.
- [x] Table 12: from the text extraction (page 16). Speedup ratios and the per-step cross-check are our calculation.
- [x] Figures 1-6: cropped from the PDF (pages 2, 8, 15, 17, 18); each crop read to confirm it shows the figure and nothing else. Captions summarised in the text, not copied into the images.
- [x] Approximate readings from Figs. 1, 2, 3, 5, 6 are marked as approximate. Fig. 4 positions are read as 0-indexed.
- [x] Claims about the paper's text ("up to 27%", "40%", "20%", "+1-5%", "2-3× wider", "matched or modestly higher NFE", "monotonic", "consistently") checked against the tables; see §7.
- [x] License: CC BY 4.0 (arXiv abstract page, "view license" link, checked via WebFetch on 2026-10-31).
- [x] Dates and version: arXiv v5 (25 May 2026); v1 submitted 23 June 2025 (from the arXiv page via WebFetch).
- [x] Second-agent review against the PDF: done 2026-10-31 (Sonnet, high effort); Tables 1-12 re-read from the page images and confirmed; its fixes were applied.
- [ ] Human review: pending.
- [ ] Not read in full: the proof bodies in Appendix C (C.1 to C.3 are summarised by their statements and the proof outlines). Appendix D (qualitative trajectories) was skimmed, not read in full.
- [ ] Not verified: whether the AR baseline details or the DUS code (github.com/omerlux/DUS) resolve §7 items 1, 2, 3 or 16. We did not open the repository.

Verification date: 2026-10-31. Verified by: agent (Claude Code), no human review.
