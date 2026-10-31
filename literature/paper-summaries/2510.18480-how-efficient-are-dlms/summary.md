---
type: paper
status: draft
created: 2026-10-31
updated: 2026-10-31
author: ciro
written_by: claude-code
tags: [paper, summary, efficiency, benchmarking, roofline, arithmetic-intensity, kv-cache, batch, parallel-decoding, ar-vs-dlm, issue-12]
stage: 2
source: "Peng et al. (2025): How Efficient Are Diffusion Language Models? A Critical Examination of Efficiency Evaluation Practices. arXiv:2510.18480v3. https://arxiv.org/abs/2510.18480"
arxiv_id: "2510.18480"
verified_against_pdf: false
related: ["[[llada-8b]]", "[[nfe]]", "[[count-rule]]", "[[stage-2-efficient-planners]]", "[[open-questions]]", "[[2026-10-28-ar-laptop-smoke]]", "[[2026-10-26-h001-smoke]]", "[[ADR-0007-claims-and-evidence]]", "[[glossary]]"]
---

# Peng et al. (2025): how efficient are diffusion language models?

> **No human review yet.** An agent (Claude Code) wrote this summary from a full read of the PDF (18 pages, arXiv v3). A second agent reviewed it against the PDF (2026-10-31) and its fixes were applied; a human review is still pending. No conclusion here has been checked by a person. Numbers read off a plot are marked "approximate reading" and have not been re-measured.

Claim markers used in this note:

- `[sourced: Peng et al. 2025, §x / Fig. y / Table z]`: stated by the paper in that section, figure or table. Values read off a plot's axes are marked `[sourced: Peng et al. 2025, Fig. y, approximate reading]`.
- `[sourced: Kim et al. 2025, §x]`: a statement about the Kim et al. paper (arXiv 2510.04146), checked in its PDF.
- `[measured: link]`: our own measurement, with a link to the experiment note. This note has none of its own; the links point to our AR laptop run.
- `[hypothesis]`: our interpretation, not verified. Derived arithmetic is marked `[hypothesis: my calculation]`.
- "Not stated" means the paper does not say, and this note does not fill the gap.

---

## 1. Record

| Field | Value |
|---|---|
| Title | How Efficient Are Diffusion Language Models? A Critical Examination of Efficiency Evaluation Practices |
| Authors | Han Peng, Peiyu Liu, Zican Dong, Daixuan Cheng, Junyi Li, Yiru Tang, Shuo Wang, Wayne Xin Zhao (Renmin University of China; University of International Business and Economics; Tsinghua University; City University of Hong Kong) `[sourced: title page]` |
| Version read | **v3**, submitted 10 Nov 2025 (the stamp on the PDF reads "arXiv:2510.18480v3 [cs.CL] 10 Nov 2025"). `[sourced: PDF stamp]`. The arXiv abstract page lists v1 on 21 Oct 2025 and v3 on 10 Nov 2025, and says v2 was withdrawn. That page was read with a summarizing fetch, not raw HTML, so re-check it. |
| Link | https://arxiv.org/abs/2510.18480. Local PDF: `literature/pdfs/2510.18480-how-efficient-are-dlms.pdf` (git-ignored). |
| License | **CC BY 4.0.** The arXiv abstract page links "view license" to `licenses/by/4.0/` (checked by downloading the abstract page's HTML on 2026-10-31). |
| Venue | None. The paper calls itself "this technical report" `[sourced: §1, p.2]`. arXiv category cs.CL. |
| Paper type | Empirical study with a small analytical part. It proposes no new method. It (i) benchmarks three model types on one GPU, (ii) builds an analytical model of throughput, and (iii) measures two acceleration strategies for diffusion models. `[sourced: §1, contributions list]` |
| Models | LLaDA-8B-Instruct (DLM), LLaMA-3.1-8B-Instruct (AR), Fast-dLLM v2-7B (block diffusion). `[sourced: §4.2.3]` |
| Hardware | One NVIDIA A800 (80 GB), FP16, in one Conda environment with fixed PyTorch and CUDA versions. `[sourced: §4.2.1]` |
| Framework | Hugging Face Transformers. Attention for all models uses `torch.nn.functional.scaled_dot_product_attention` (SDPA). `[sourced: §4.2.1]` |
| Benchmarks | GSM8K only, 100 sampled examples, for all performance runs. Prompt length is set by 0-shot vs. 5-shot prompting. `[sourced: §4.2.2, §5.1.1]` Accuracy is not reported in numbers (see §8). |
| Why we read it | Issue #12 cites this paper, and the reader's guide for our AR-vs-dLLM speed protocol depends on it. Kim et al. (2510.04146) was read first: [Kim et al. 2025 summary](../2510.04146-performance-characterization/summary.md). |

---

## 2. The question and why it matters for our project

**The paper's question.** Open diffusion language models (dLLMs) are reported to be slower than autoregressive (AR) models of similar size, even though a dLLM can in principle produce several tokens per forward pass. The authors ask three research questions: how DLMs compare with AR in efficiency (RQ1), how the throughput differences can be explained theoretically (RQ2), and how acceleration strategies change the picture under different conditions (RQ3). `[sourced: §4.1]`

**Short answer from the paper.** Under the default implementations, AR models have the highest throughput, block diffusion is in the middle, and the full (non-block) DLM is the slowest. The DLM's throughput falls as generation length grows and stays flat as batch size grows. Two acceleration methods, dual cache and confidence-aware parallel decoding, help a lot at batch size 1. Only parallel decoding beats AR in the paper's figures, and only at small batch (Fast-dLLM v2 up to batch 2 to 4, LLaDA at batch 1 with 0-shot prompts). LLaDA with dual cache stays below AR in every panel (approximate reading, Figs. 5 and 6). Their advantage shrinks as batch size grows. `[sourced: Abstract; §5.1.1, §5.1.2 Summary boxes; §5.3 Summary]`

**Why it matters for us.**

1. **Issue #12** asks for a speed protocol that does not overclaim. This paper is the source for the batch-size point that issue #12 makes: the dLLM advantage at batch 1 shrinks with batch size. `[sourced: issue #12 body, "Context"]` This note checks each of those claims against the paper.
2. **Our `threshold` count rule is the paper's parallel decoding.** Our vault defines `threshold` as the Fast-dLLM confidence rule: reveal every position in the block whose confidence exceeds τ (0.9 by default), and at least one if none does (our vault concept note, [count-rule](../../../vault/10-research/concepts/count-rule.md)). That is the mechanism the paper calls confidence-aware parallel decoding (`[sourced: Peng et al. 2025, §2.2.2, §4.2.3]`), so the paper's batch-size results bear on our `threshold` rule. The paper does not state its τ, and it does not study our planners, so this link is a [hypothesis] (see §3.10 and §9).
3. **Forcing AR past its end-of-sequence token.** The paper's speed numbers for AR come from runs forced to a fixed length, even after `<eos>`. Our `speed_ar.py` default is different: it counts only real tokens up to the first stop id. Our protocol has to choose, and §5.6 and §11 explain why this matters.
4. **Our one AR speed run** (Qwen3-0.6B, RTX 4050 laptop, bf16) shows throughput rising about 6.9 times from batch 1 to batch 8 `[measured: [2026-10-28-ar-laptop-smoke](../../../vault/30-experiments/2026-10-28-ar-laptop-smoke.md)]`. The paper's batch-size shape can be compared with that run only loosely: the models, GPUs and dtypes differ (see §8).

**What this paper adds over Kim et al. 2025 (2510.04146).** Both papers use the roofline model and the same arithmetic-intensity framing, and Peng et al. say they follow Kim's approach `[sourced: Peng et al. 2025, §4.2.4, "following the approach of Kim et al. [18]"]`. The table below uses only what the two PDFs state.

| Aspect | Kim et al. 2025 (`[sourced: Kim et al. 2025]`) | Peng et al. 2025 (`[sourced: Peng et al. 2025]`) |
|---|---|---|
| Models | LLaMA-3-8B-Instruct (ARM) and LLaDA-8B-Instruct (DLM) `[sourced: Kim §3.1]` | LLaMA-3.1-8B-Instruct, LLaDA-8B-Instruct, and Fast-dLLM v2-7B (block diffusion) `[sourced: §4.2.3]` |
| Hardware | RTX A6000 48 GB for the roofline and runtime analysis; A100 80 GB for the batch sweep `[sourced: Kim §3.1, §3.3, §3.5]` | A800 80 GB only `[sourced: §4.2.1]` |
| Precision and framework | FP16, PyTorch/CUDA `[sourced: Kim §3.1]` | FP16, Hugging Face Transformers, SDPA `[sourced: §4.2.1]` |
| Workloads | Runtime at B=1 with prompts 128 and 2k, sweeping generation length L_g; batch sweep at L_g=128, block size G=32, K=L_g `[sourced: Kim §3.3, §3.5]` | GSM8K, 100 examples, 0-shot and 5-shot, generation lengths 64 to 2048 (Fig. 1 goes to 10k); batch sweep at L_g=256 with prompts 40 (0-shot) and 920 (5-shot) `[sourced: §4.2.2, §5.1.1, §5.1.2]` |
| Acceleration studied | The LLaDA dual cache from Fast-dLLM, for block-wise decoding `[sourced: Kim §3.1]`. Kim Appendix C fixes fewer diffusion steps K, which is a different lever `[sourced: Kim App. C, Fig. 5]`. | Dual cache, and confidence-aware parallel decoding for both LLaDA and Fast-dLLM v2 `[sourced: §4.2.3, §5.3]` |
| Confidence-aware parallel decoding | Not measured. Kim's discussion names "confidence-based multi-token finalization" as a future direction `[sourced: Kim §4, and App. C text]`. | Measured, for throughput versus length and batch `[sourced: §5.3]`. |
| Metric | Runtime in ms and tokens/s `[sourced: Kim §3.3, §3.5]` | End-to-end tokens/s, plus analytical AI and FLOPs/token `[sourced: §4.2.4, §5.2]` |
| Quality | GSM8K and HumanEval for the step-reduction sweep `[sourced: Kim App. B, App. C]` | Not reported in numbers `[sourced: §4.2.3, "we further verify that the accuracy remains aligned"; no numbers in the paper]` |
| Main addition | A roofline and asymptotic analysis; profiling `[sourced: Kim §1]` | A throughput model: throughput = FLOPs/s ÷ FLOPs/token `[sourced: §5.2.1, Eq. 3]`. A critique of efficiency evaluation practice `[sourced: §1, §3]`. Measured acceleration results across batch sizes `[sourced: §5.3.2]`. |

In short, Kim et al. ask why the DLM's arithmetic intensity is high and what limits it. Peng et al. ask what throughput a practitioner actually gets under a range of lengths and batch sizes, whether the common acceleration methods change the ranking, and how the field should report efficiency. The concepts Kim et al. explain (roofline, arithmetic intensity, KV cache, prefill vs. decode) are not repeated at full depth here; see [Kim et al. 2025 summary §3](../2510.04146-performance-characterization/summary.md) for those.

---

## 3. Concepts needed, explained from scratch

This section explains what the paper assumes. Background concepts are labeled as background. Where the paper says something specific, it is marked `[sourced: ...]`.

### 3.1 End-to-end throughput

**Definition.** The paper's throughput is "the number of generated tokens divided by the total wall-clock time, measured from the start of the generation process to the completion of the final token" `[sourced: Peng et al. 2025, §4.2.4]`. It is measured for the whole generation, not for one forward pass.

**Two points the paper does not state.** (a) Whether the prompt's prefill pass is inside the timer. The sentence "from the start of the generation process" suggests yes, but it is not explicit. (b) How the count is taken for a batch. The paper's own numbers settle the second point. Batch 128 reaches about 2,000 tokens/s for LLaMA-3.1 at 0-shot (Fig. 2a, approximate reading), while batch 1 gives about 60 tokens/s (Fig. 1a, approximate reading). Only the aggregate count across the batch can produce that ratio. `[sourced: Fig. 1a, Fig. 2a, approximate readings]` `[hypothesis: my reading that the metric is aggregate across the batch; not stated in the text]`

**Worked example (arithmetic, [hypothesis: my calculation]).** Two sequences of 256 generated tokens each finish in 10 s. Aggregate throughput is 512 / 10 = 51.2 tokens/s. Per-sequence throughput is 256 / 10 = 25.6 tokens/s. Both numbers are valid, but they answer different questions. A user who sends one request cares about the second. A server operator cares about the first. This distinction matters for §11.

### 3.2 Forced continuation past `<eos>`

An autoregressive model emits an end-of-sequence token (`<eos>`) when its answer is complete. A diffusion model with a fixed step budget writes its whole canvas of positions, and the paper's LLaDA setting uses one step per output position `[sourced: §4.2.3]`. So a plain AR run and a plain DLM run do not produce the same number of tokens or spend the same time. The paper forces the AR and block-diffusion models to keep generating after `<eos>` until the target length is reached `[sourced: §4.2.2]`. §5.6 explains the rule and its cost.

### 3.3 Batch size, aggregate throughput, and per-request latency

Batch size B is how many sequences run in one forward pass. The weights are read once per forward and serve all B sequences, but the KV cache is read separately for each sequence `[background]`. So batching raises throughput until memory runs out (OOM) or the GPU becomes compute-bound.

Per-request latency is the time one request takes from start to finish. Under batching, all B requests finish together, so the latency of each request is the batch time. The paper reports only aggregate throughput, not per-request latency. Our own speed script reports both `[measured: [2026-10-28-ar-laptop-smoke](../../../vault/30-experiments/2026-10-28-ar-laptop-smoke.md)]`.

### 3.4 FLOPs, bytes moved, and arithmetic intensity

- **FLOP**: one floating-point operation. A matrix-vector product with an n × n matrix in FP16 costs about 2n² FLOPs (one multiply and one add per weight) `[background]`.
- **Bytes moved (MOPs)**: bytes read from or written to GPU memory. In decoding, the dominant reads are the weights and the KV cache `[background; Peng §5.2.2]`.
- **Arithmetic intensity (AI)**: FLOPs divided by bytes moved, as in Eq. 1 `[sourced: Peng et al. 2025, §4.2.4, Eq. 1]`.

At batch 1, one decode step reads every weight to produce one token, so AI is about 1 FLOP per byte, whatever the model size `[sourced: Peng et al. 2025, §5.2.2 and Fig. 3a]`. Each extra sequence in the batch reuses the same weight reads, so AI grows roughly linearly with B `[sourced: Peng et al. 2025, §5.2.2, "AI is O(B)"]`.

### 3.5 Roofline model, ridge point, memory-bound and compute-bound

The roofline model plots attainable performance against AI. Attainable performance is the smaller of two ceilings: peak compute (flat) and memory bandwidth times AI (sloped). The ridge point is where they meet, given by Eq. 2 `[sourced: Peng et al. 2025, §4.2.4, Eq. 2]`:

$$\text{AI}_{\text{ridge}} = \frac{P_{\max}}{B_{\text{mem}}}$$

Below the ridge a workload is **memory-bound**: time is set by bandwidth, and extra FLOPs are free. Above it, the workload is **compute-bound**: time is set by peak FLOP/s `[sourced: Peng §4.2.4; Peng §5.2.1]`.

The paper's figures draw one ridge: **153.02 FLOPs/Byte** `[sourced: Peng et al. 2025, Figs. 3 and 4 labels]`. The paper does not state how 153.02 was derived. It names the A800 as the GPU (§4.2.1) but gives neither its peak FLOP/s nor its bandwidth. Kim et al. use a different GPU and get a ridge of 201.6 FLOP/byte for the A6000 `[sourced: Kim et al. 2025, App. A]`. Two papers, two ridges, two GPUs: the ridges are not comparable, and §9 lists the open check.

**Why this matters for the reader.** A workload with high AI is not necessarily fast. High AI means the GPU is busy. If much of the work is wasted, the GPU is busy doing useless work. The paper uses this point to explain why DLMs show higher FLOP/s but lower throughput (§5.2 summary, §7).

### 3.6 Prefill and decode

- **Prefill**: process all prompt tokens at once. Many positions are processed in parallel, so the workload is matrix-matrix and usually compute-bound.
- **Decode**: produce tokens one at a time (AR) or one diffusion step at a time (DLM). The workload is closer to matrix-vector and usually memory-bound at small batch `[background]`.

The paper's sequence-length experiments measure whole generations, so prefill and decode are mixed in every number. The paper does not report them separately `[sourced: Peng et al. 2025, §4.2.4; not stated: split]`.

### 3.7 KV cache, and why bidirectional attention breaks it

An AR model caches the key and value vectors of each past token, so it does not recompute them at each step. The cache is valid because each token attends only to earlier tokens, so those vectors never change `[background]`. A DLM uses bidirectional attention: when a position is revealed, the keys and values of all other positions change. A standard KV cache cannot be reused across diffusion steps `[sourced: Peng et al. 2025, §2.1.2: "vanilla bidirectional attention is not compatible with KV caching"]`.

### 3.8 Block diffusion, in two versions

The paper uses "block diffusion" for models that are autoregressive across blocks and diffusion-like inside each block. Two versions appear in this paper, and they are different things:

1. **Natively block-trained, Fast-dLLM v2-7B.** Peng et al. say Fast-dLLM v2 is built "from autoregressive ones", i.e., trained from an existing AR model `[sourced: §2.1.3, citing Fast-dLLM v2]`. It "generates text block by block... predicted in parallel internally," and it supports a KV cache `[sourced: §4.2.3]`. In the paper's default setting it still produces about one token per step `[sourced: §4.2.3]`.
2. **Block-wise LLaDA with an approximate cache.** Kim et al. note that LLaDA has no KV cache, so they use the LLaDA "dual cache" variant from Fast-dLLM `[sourced: Kim et al. 2025 §3.1]`. Peng et al. use the same method, named "+dual cache" in their figures `[sourced: Peng §4.2.3, §5.3]`.

Do not merge the two. Fast-dLLM v2 was trained for block decoding. LLaDA+dual cache applies a cache to a model that was not trained for it.

### 3.9 Dual cache

Peng et al. describe dual cache as "a DualCache (prefix + suffix) to improve reuse while bounding quality loss" `[sourced: Peng et al. 2025, §2.2.1, citing Fast-dLLM]`. Kim et al. describe it as the variant of Fast-dLLM that keeps approximate KV caching for the prompt and for non-active blocks `[sourced: Kim et al. 2025, §2 and §3.1]`.

The mechanism, as I read the name and Kim's description: [hypothesis: my reading, not checked against Fast-dLLM] the cache holds the keys and values of the prefix (the prompt and finished text) and of the suffix (the still-masked positions after the active block). Only the active block is recomputed at each step. The cached suffix is stale, which is the "approximate" part. The paper does not state the block size or refresh schedule for dual cache beyond the Fast-dLLM settings `[sourced: §4.2.3, "according to their original papers' settings"]`.

### 3.10 Confidence-aware parallel decoding and tokens per forward (TPF)

**Method.** A diffusion model predicts a distribution for each masked position. Confidence-aware parallel decoding reveals every position whose top predicted probability is above a threshold in the same step. Positions below the threshold stay masked for later steps `[sourced: Peng et al. 2025, §2.2.2, describing Fast-dLLM]`. The paper does not state the threshold it used, only that it followed Fast-dLLM's settings for GSM8K `[sourced: §4.2.3; not stated: the threshold value]`.

**Why tokens interfere.** The paper's own framing: "token predictions interfere with each other because they are dependent" `[sourced: §2.2.2]`. If two adjacent masked positions are both revealed at once, each was predicted without seeing the other. This is the mechanism behind the spelling and word-splitting risks our H-001 hypothesis is about `[hypothesis: our interpretation; the paper does not discuss words, subwords or Spanish]`.

**TPF.** Tokens per forward pass, the number of tokens revealed per forward. The paper cites a dInfer paper for the term and says TPF "directly reflects how efficiently a model converts computational intensity into output throughput" `[sourced: Peng et al. 2025, §5.3.1, citing dInfer]`. The paper does not report TPF values anywhere in its results `[sourced: absence; the term appears once, §5.3.1]`. A reader cannot check the claim against TPF numbers from this paper.

### 3.11 The throughput identity (Eq. 3)

Peng et al. write throughput as a ratio of two rates, Eq. 3 `[sourced: Peng et al. 2025, §5.2.1]`:

$$\text{Throughput} = \frac{\text{Generated tokens}}{\text{Generation time}} = \frac{\text{FLOPs}/\text{Generation time}}{\text{FLOPs}/\text{Generated tokens}} = \frac{\text{FLOPs per second}}{\text{FLOPs per token}}$$

This is an identity: the same quantity written two ways. Its use is interpretive. Throughput depends on how fast the GPU does FLOPs (hardware) and on how many FLOPs each token costs (model and algorithm). The paper uses Eq. 3 to split the explanation in two.

**Toy example ([hypothesis: my calculation, round numbers not from the paper]).** Suppose the GPU sustains 100 TFLOP/s on a workload, and the model needs 10 GFLOPs per generated token. Then throughput = 100 × 10¹² / 10 × 10⁹ = 10,000 tokens/s. Real runs never reach the sustained rate, so this is a ceiling, not a prediction.

**Dependence on steps ([hypothesis: my reading of §5.2.3 and Table 1]).** A DLM does K forward passes for T tokens, each forward costing F FLOPs. FLOPs per token = K·F / T. If the DLM reveals TPF tokens per forward, K = T / TPF, so FLOPs per token = F / TPF. Halving the number of forward passes at the same per-forward cost halves the FLOPs per token. This is why §6 of the paper says "the total diffusion sampling steps can be reduced to further lower the average FLOPs/token" `[sourced: Peng et al. 2025, §6, "Optimization for Computational Efficiency"]`.

### 3.12 FLOPs per token (Eq. 4) and what the paper actually computes

Eq. 4 defines FLOPs per token as the total theoretical FLOPs of a whole generation divided by the number of generated tokens `[sourced: Peng et al. 2025, §5.2.1, Eq. 4]`. These FLOPs are **analytical**: the paper gives asymptotic expressions (Table 1, §6.3 of this note) and never counts FLOPs with a profiler. The paper does not state that it profiled anything, and its method text describes the AI figures as "estimated values" `[sourced: §5.2.1, "Figure 3 and Figure 4 present these estimated values"]`.

### 3.13 Out of memory (OOM)

At large batch, the KV cache (for AR and block models) or the full activations (for the naive DLM) exceed GPU memory and the run fails. The paper marks OOM points in its batch figures `[sourced: §5.1.2]`. A run that hits OOM has no throughput value at that batch, so the largest batch that fits is itself a result.

---

## 4. The evaluation-practice critique (§1 and §3)

This is the paper's main contribution outside its measurements. The introduction names three problems: scope, infrastructure, and metrics `[sourced: §1, p.2]`. Section 3 expands each one.

### 4.1 Evaluation Scope

**The claim.** "Prior evaluations often compare DLMs and AR models in limited conditions, such as single instance inference or fixed generation length. These constrained conditions fail to capture performance across diverse settings and poorly represent real-world use" `[sourced: §1, p.2]`. Section 3 adds that the evaluations "primarily focus on simplified and constrained settings--most notably using a batch size of one and fixed output lengths" `[sourced: §3]`.

**What "constrained" means here.** Two choices recur in the acceleration papers the authors review: batch size 1, and a fixed output length. Both are reasonable for a single user with a fixed budget. Neither describes a server with many requests, or a workload where answers have different lengths. The paper's point is that conclusions drawn under those two choices may not hold elsewhere.

**What the paper shows.** Its own data support the point, in both directions:

- At batch 1 with default settings, the DLM is slowest at every length (Fig. 1). `[sourced: §5.1.1]`
- At batch 1 with acceleration (Fig. 5), block diffusion with parallel decoding is faster than AR at every length tested, and LLaDA with parallel decoding is faster than AR in the 0-shot setting (approximate reading). `[sourced: §5.3.1, Fig. 5a, approximate reading]`
- Across batch sizes the order flips. The accelerated block model beats AR only at batch 2 to 4, and AR wins above that (§6.5). `[sourced: §5.3.2, Fig. 6]`

So the same method wins or loses depending on the scope chosen. A paper that reports only batch 1 would report the win and not the loss.

**What the critique leaves out.** The critique asks for diverse tasks and output-length distributions `[sourced: §3]`. The paper itself uses one dataset (GSM8K) and one GPU. Its generation lengths are fixed targets, and its batch sizes are fixed for each run. It does not study a distribution of output lengths, even though §6 names variable-length generation as an open problem `[sourced: §6, "Variable-Length Generation in DLMs"]`.

### 4.2 Infrastructure Implementation

**The claim.** Some DLM papers rely on "hybrid or proprietary infrastructure implementations, mixing algorithmic innovations with kernel- or system-level optimizations," which "blurs the boundary between algorithmic and engineering gains" `[sourced: §1, p.2]`. Some closed-source DLMs report high decoding speeds that cannot be checked `[sourced: §3]`.

**What the paper does about it.** It uses one framework (Hugging Face Transformers), one attention kernel for all models (SDPA), one GPU, one dtype, and one environment `[sourced: §4.2.1]`. This is a fair attempt at controlled conditions, but two gaps remain. First, the three models are three released checkpoints with different architectures and training histories, and the paper does not say which modelling code it ran for each one (official repositories or a shared implementation) `[not stated]`. Second, SDPA is used for attention only; the linear layers, normalization and sampling loop are not described `[hypothesis: the paper states only the attention kernel; other differences are possible]`.

**A consequence the paper does not discuss.** The AR baseline is also plain Hugging Face code, not an optimized serving engine. The paper states only that it uses Hugging Face Transformers (§4.2.1), so its AR numbers are probably not best-case AR numbers [hypothesis: "eager" is our word; the paper does not say whether torch.compile or other optimizations were used]. This matters for the baseline issue in §11.

### 4.3 Efficiency Metrics

**The claim.** Reported metrics are inconsistent. Some studies report latency per token; others report throughput on specific hardware. "These metrics, while useful, often fail to capture the complete picture" `[sourced: §3]`. A model may show high throughput while each step is expensive, so the total cost can still be high, "especially relevant for DLMs, which often require more operations per token than AR models" `[sourced: §3]`.

**The proposal.** The paper suggests including standardized metrics such as "FLOPs per token or throughput under fixed resource constraints" `[sourced: §3, "Examples might include..."]`. The wording is a suggestion, not a required protocol. Issue #12's point 5 reads it as a recommendation to report FLOPs per token next to throughput `[sourced: issue #12, "FLOPs"]`. That reading is stronger than the text.

**Our metrics compared.** Throughput is measured (wall clock). AI and FLOPs per token are analytical. The number of forward passes (NFE) is counted in our decode loop, which is the measured quantity closest to the paper's FLOPs per token. `[hypothesis: this comparison is ours; the paper does not discuss NFE]`

### 4.4 Is the paper itself held to these standards?

Partly. It uses one framework, one GPU, one dataset, and 100 examples. It does not report repeats, variance, or seeds `[sourced: §4.2, §5.1.1; absence]`. It says it verified accuracy but reports no accuracy numbers `[sourced: §4.2.3]`. It also compares three different model families: a Llama-family AR model, a from-scratch LLaDA `[sourced: §2.1.2, "trained from scratch"]`, and Fast-dLLM v2, which is built from an AR model `[sourced: §2.1.3, §4.2.3]`. A throughput difference between them therefore mixes architecture, training and implementation. The paper's own critique applies to it, and §8 lists these limits in full.

---

## 5. Experimental setup (§4)

### 5.1 Research questions

- **RQ1**: how DLMs compare with AR models in efficiency, varying prompt length, generation length and batch size `[sourced: §4.1]`.
- **RQ2**: how to explain the variation theoretically, in FLOPs/s and FLOPs/token `[sourced: §4.1]`.
- **RQ3**: how acceleration strategies help under different conditions `[sourced: §4.1]`.

### 5.2 Models and default decoding

| Model | Role | Default decoding (as the paper describes it) | Source |
|---|---|---|---|
| LLaDA-8B-Instruct | DLM | Steps match output length, so about one token per step; no KV cache | `[sourced: §4.2.3]` |
| LLaMA-3.1-8B-Instruct | AR | Left-to-right, one token per step, with KV cache | `[sourced: §4.2.3]` |
| Fast-dLLM v2-7B | Block diffusion | Block by block; inside a block, tokens are predicted in parallel; about one token per step; with KV cache | `[sourced: §4.2.3]` |

The paper's default for LLaDA is "optimal performance when the number of sampling steps matches the output length" `[sourced: §4.2.3]`. So the default already fixes the step budget to one token per step.

### 5.3 Prompts, generation lengths, and batch settings

- **Sequence-length study (RQ1, §5.1.1):** 100 GSM8K examples. 0-shot and 5-shot prompts. Batch size 1. Generation lengths 64, 128, 256, 512, 1024 and 2048 tokens `[sourced: §5.1.1]`. Figure 1(c) extends to 10k tokens for AR and block diffusion only, and the text does not describe that panel `[sourced: Fig. 1c caption; §5.1.1 silent]`.
- **Batch-size study (§5.1.2):** the same models and data. Generation length 256. Prompt length 40 tokens (0-shot) and 920 tokens (5-shot). Batch sizes listed as 1, 2, 4, 8, 16, 20, 24, 32 and 64 `[sourced: §5.1.2]`. The figures also contain points at 12, 28 and 128 (see §9).
- **Acceleration studies (§5.3):** the same setup as RQ1, with dual cache and parallel decoding added `[sourced: §5.3]`.

**What "5-shot" means here.** Five solved examples are placed in the prompt before the question, so the prompt is much longer. The paper uses this to change prompt length, not the task `[sourced: §4.2.2, "The prompt length is controlled by adjusting the number of examples"]`.

**Why sample 100 examples?** The paper does not give a reason beyond the sample size `[not stated]`. The paper does not say how the 100 examples are aggregated into one throughput number per configuration (mean of per-example rates, or total tokens over total time), nor how many times each configuration was run.

### 5.4 Acceleration settings

- **Dual cache (LLaDA):** the "+dual cache" variant of Fast-dLLM, to reduce per-step computation `[sourced: §4.2.3]`.
- **Confidence-aware parallel decoding (LLaDA and Fast-dLLM v2):** the "+parallel" variant, to reduce the number of steps `[sourced: §4.2.3]`.
- **Hyperparameters:** "configured according to their original papers' settings for GSM8K" `[sourced: §4.2.3]`. The threshold value, block size, and the cache refresh schedule are not stated in the paper `[not stated]`.

### 5.5 Metrics

- Throughput: §3.1 of this note, quoted from §4.2.4 `[sourced: §4.2.4]`.
- Arithmetic intensity: Eq. 1, FLOPs per byte moved `[sourced: §4.2.4]`.
- Ridge: Eq. 2 `[sourced: §4.2.4]`.

### 5.6 Forced continuation: why and at what cost

**The rule.** "For AR and block diffusion models, we enforce generation to continue until the target length is met (i.e., ranging from 64 to 2048), even after an '<eos>' token is produced, to ensure a fair comparison of throughput" `[sourced: §4.2.2]`. The paper uses the same rule in §5.1.1 `[sourced: §5.1.1: "we enforce them to generate an '<eos>' token until the generation exceeds the target length"]`. The DLM is not described as forced, because its fixed step budget already produces the full target length `[sourced: §4.2.3; reading: the paper describes the LLaDA default as one token per step, so it always fills the canvas]`.

**Why (the paper's stated reason and our reading).** The stated reason is "to ensure a fair comparison of throughput" `[sourced: §4.2.2]`. Our reading: a DLM with a fixed step budget always spends its full budget, while an AR model that stops early spends less time per request. Forcing AR to the target length makes both models run the same number of positions, so the two throughputs share the same denominator `[hypothesis: our reading of the purpose]`.

**The cost.** Four costs follow, each marked as our reasoning:

1. **Per-request latency for AR is overstated.** If a GSM8K answer needs 100 tokens and the AR run is forced to 256, the AR run pays 256 tokens of time. In real use it pays 100. So the forced setting makes AR look slower per request than it would be in real use, and that bias favors the DLM `[hypothesis: my reasoning; the paper does not report answer lengths]`. A DLM with a fixed budget does not gain from stopping, but it may pay for a long canvas it does not need, which is the waste §6 concedes `[sourced: §6, "if it is too long, excessive computation is wasted"]`.
2. **Throughput per token is roughly unaffected.** Tokens per second is an average rate, so forcing AR to run longer changes the total time and the token count together. This is why the tokens/s numbers are still informative for the batch and length curves `[hypothesis: my reading]`.
3. **The KV cache grows with the forced length, not the real length.** The attention cost of AR at each step depends on the context length `[sourced: §5.2.2, Eq. 5 discussion]`. Forced length makes the AR context longer than a real answer would produce `[hypothesis: my reasoning]`.
4. **The workload is not a real workload.** The forced tokens after `<eos>` have no value. A user never sees them. The paper's results describe a fixed-length job, and §6 names variable-length generation as an open problem `[sourced: §6]`.

**The mapping to our code.** Our `scripts/speed_ar.py` has two modes `[sourced: repo file, scripts/speed_ar.py docstring]`:

- Default: counts only real new tokens up to the first stop id, so an early `<eos>` shortens the run. This is closer to real use.
- `--fixed-length`: forces exactly N tokens (min_new_tokens = N, no eos). This mirrors the paper's rule.

Our protocol should report both modes with labels (§11).

### 5.6.1 How the paper groups acceleration methods (§2.2, background only)

The paper sorts acceleration work into two families `[sourced: §2.2]`. (1) Cheaper steps: sequence-level KV cache (Fast-dLLM DualCache, DPad, Sparse-dLLM) and step-level feature reuse (dKV-Cache, dLLM-Cache, FreeCache). (2) Fewer steps: parallel decoding (Fast-dLLM's confidence threshold) and distillation (Progressive Distillation, Di4C, DLM-One). For block diffusion it names BD3-LM (trained from scratch), D2F (from a diffusion backbone) and Fast-dLLM v2 (from an AR model) `[sourced: §2.1.3]`. The experiments test only two of these methods, both from Fast-dLLM: dual cache and parallel decoding `[sourced: §4.2.3]`. The paper does not benchmark any other method it lists.

### 5.7 What the paper does not state

- Whether prefill is included in the timer (§3.1 of this note).
- How the 100 examples are batched, and how the batch is padded.
- The number of repeats for each configuration, and any variance or error bars. The figures show single lines with no error bars `[sourced: Figs. 1 to 6; absence]`.
- The seed.
- The confidence threshold and the block size for the acceleration methods `[not stated]`.
- The hidden dimension d, the layer count, the number of KV heads and the FFN expansion ratio for each model, which the analytical AI formulas need `[not stated: Appendix A gives symbols only]`.
- The hardware constants behind the 153.02 FLOPs/Byte ridge `[not stated]`.
- Accuracy numbers for the accelerated runs `[not stated]`.

---

## 6. Results, section by section

Each subsection gives the paper's text claim, the figure, approximate readings, and what the figure shows. The readings were made by eye from the rendered PDF plots. Their error was not measured (the paper gives no data tables), so treat them as orientation only and do not quote them as results.

### 6.1 Effect of sequence length (§5.1.1, Figure 1)

![Figure 1: throughput against generation length for LLaDA, LLaMA-3.1 and Fast-dLLM v2 under 0-shot (a), 5-shot (b), and the long-generation setting (c)](figures/fig1-throughput-vs-generation-length.png)

*Figure 1 from Peng et al. 2025, arXiv 2510.18480, CC BY 4.0. Cropped from the PDF, content unchanged.*

**What the figure shows.** Three panels, each with throughput (tokens/s) on the y-axis.

- **(a) 0-shot, generation length 64 to 2048.** Three lines: LLaDA (blue), LLaMA-3.1 (orange), Fast-dLLM v2 (green). The orange line is the top curve. The blue line falls steeply. The green line is flat, slightly above the blue line at the start and well below the orange one.
- **(b) 5-shot.** The same models and axes, with a longer prompt. All three lines are lower than in (a), and LLaDA sits near the bottom at about 3 to 9 tokens/s.
- **(c) Long generation, 1k to 10k tokens.** Only LLaMA (AR) and Fast-dLLM v2 (block diffusion). LLaDA does not appear in this panel, and the paper does not say why `[sourced: Fig. 1c; not stated]`. The two curves decline slowly.

**Approximate readings (tokens/s).** `[sourced: Peng et al. 2025, Fig. 1, approximate reading]`

| Gen. length | (a) LLaDA 0-shot | (a) LLaMA 0-shot | (a) Fast-dLLM 0-shot | (b) LLaDA 5-shot | (b) LLaMA 5-shot | (b) Fast-dLLM 5-shot |
|---|---|---|---|---|---|---|
| 64 | ~38 | ~59 | ~47 | ~9 | ~53 | ~38 |
| 128 | ~33 | ~61 | ~47 | ~8.5 | ~54 | ~43 |
| 256 | ~25 | ~62 | ~49 | ~7.5 | ~55 | ~44 |
| 512 | ~16 | ~61 | ~49 | ~6.5 | ~55 | ~46 |
| 1024 | ~9.5 | ~59 | ~49 | ~5 | ~54 | ~46 |
| 2048 | ~5 | ~57 | ~48 | ~3.5 | ~52 | ~44 |

| Gen. length | (c) LLaMA (AR) | (c) Fast-dLLM v2 (block) |
|---|---|---|
| 1k | ~55 | ~46 |
| 2k | ~54 | ~44 |
| 3k | ~49 | ~43 |
| 4k | ~50 | ~41.5 |
| 5k | ~47.5 | ~37 |
| 6k | ~46 | ~36 |
| 7k | ~44 | ~34.5 |
| 8k | ~43 | ~33.5 |
| 9k | ~41.5 | ~33 |
| 10k | ~40 | ~32.5 |

**What the paper concludes from it** `[sourced: §5.1.1, Main Results]`:

1. "AR is faster than block diffusion, which in turn is faster than DLM" across lengths and prompts.
2. As generation length grows, the DLM falls quickly. AR and block diffusion "remain relatively stable within the 2K tokens" and then decline more slowly.
3. A longer prompt lowers throughput for all three. For AR and block diffusion the drop is "around 10%". For the DLM it is about 75% at generation length 64 and about 50% at 1024.

**Check against our reading.** The 75% and 50% figures match the approximate readings: LLaDA 0-shot to 5-shot is about 38 to 9 at length 64 (a drop of about 76%), and about 9.5 to 5 at length 1024 (about 47%). The 10% for AR matches about 59 to 53 (about 10%). `[sourced: Fig. 1, approximate reading; hypothesis: my arithmetic]` The DLM falls faster with length than the AR model: LLaDA loses about 87% of its 0-shot speed from length 64 to 2048 (38 to 5), while LLaMA loses about 3% (59 to 57). `[hypothesis: my arithmetic on approximate readings]`

**Why the DLM falls with length.** The paper's explanation: "DLM requires encoding the entire sequence when modeling each token," and the quadratic cost in sequence length `[sourced: §5.1.1, "We hypothesize that this behavior results from the quadratic computational complexity of DLM with respect to sequence length"]`. The paper says "hypothesize", so this is the paper's hypothesis, supported by the analytical model in §5.2.3. The full-sequence recomputation at every step is the mechanism (§6.3 below).

### 6.2 Effect of batch size (§5.1.2, Figure 2)

![Figure 2: throughput against batch size under 0-shot (a) and 5-shot (b) prompts for LLaDA, LLaMA-3.1 and Fast-dLLM v2](figures/fig2-throughput-vs-batch-size.png)

*Figure 2 from Peng et al. 2025, arXiv 2510.18480, CC BY 4.0. Cropped from the PDF, content unchanged.*

**What the figure shows.** Two panels, throughput (tokens/s) against batch size. The batch axis runs to 128. The 0-shot panel (a) has a y-axis to 2,000, and the 5-shot panel (b) to 450.

- **LLaDA (blue)** is nearly flat and low. In (a) it stays below about 30 tokens/s up to batch 32, and it ends at batch 32 (OOM beyond). In (b) it is flat at about 5 to 8 tokens/s up to batch 8, and it ends at batch 8.
- **LLaMA (orange)** rises steeply and then bends. In (a) it goes from about 60 at batch 1 to about 400 at batch 8, about 720 at 16, about 1,190 at 32, about 1,870 at 64 and about 2,010 at 128 (approximate readings). In (b) it goes from about 55 at batch 1 to about 225 at 8, about 320 at 20, about 358 at 32, about 404 at 64 and about 425 at 128.
- **Fast-dLLM v2 (green)** rises quickly to about 250 at batch 16 (0-shot) and then flattens, reaching about 300 at 64 and about 320 at 128. In (b) it reaches about 125 at batch 16 and about 165 at 128.

**The OOM statement, mapped explicitly.** The text says the DLM "becom[es] out-of-memory with the batch sizes of 16 and 64 under the long and short prompt lengths" `[sourced: §5.1.2]`. The figure shows what that means: the long-prompt (5-shot) LLaDA series ends at batch 8, so the first OOM is at batch 16. The short-prompt (0-shot) series ends at batch 32, so the first OOM is at batch 64. The text's "16 and 64" therefore maps to 5-shot and 0-shot respectively. `[sourced: Fig. 2, reading]`

**Checks.** The text says the DLM's throughput "remains consistent across different batch sizes," which matches the flat LLaDA lines. The text says AR "keeps increasing." The LLaMA line in (a) is still rising from 64 to 128, but only by about 7%, so it is nearly flat there. `[sourced: Fig. 2a, approximate reading]` The text's batch list (1 to 64) is shorter than the plotted range (to 128). See §9.

**What the paper concludes** `[sourced: §5.1.2, Summary]`: DLM throughput is nearly constant with batch; AR and block diffusion are "rising rapidly at first and then gradually stabilizing as batch size increases." The paper suggests the DLM is "compute-bound", which is the roofline explanation in §6.3.

### 6.3 Theory: throughput, FLOPs per token, and arithmetic intensity (§5.2)

**The three quantities in the paper's model.** The paper's throughput model has three pieces: FLOPs per second (hardware side), FLOPs per token (model side), and their ratio, Eq. 3 (§3.11 of this note). `[sourced: §5.2.1]` For each of the three architectures, Table 1 gives the asymptotic forms. The table is reproduced below from the PDF page, with the symbols transcribed from the rendered image, not the text extraction.

**Table 1 (Peng et al. 2025, p.10)** `[sourced: Peng et al. 2025, Table 1]`. Gray rows in the original are derived from Kim et al.'s asymptotic analysis `[sourced: Table 1 caption]`.

| | AR | Block diffusion | DLM |
|---|---|---|---|
| **FLOPs per second, memory-bound** | O(B_mem·B) if L ≪ d; O(B_mem) if L ≫ d | O(B_mem·B·G) if L ≪ d; O(B_mem·G) if L ≫ d | O(B_mem·B·L) if L ≪ d; O(B_mem·L) if L ≫ d |
| **FLOPs per second, compute-bound** | P_max | P_max | P_max |
| **Generated tokens** | B·L_g | B·L_g ≈ B·K | B·L_g ≈ B·K |
| **FLOPs per token** | O(d²) + O(L·d) | O(G·d²) + O(G·L·d) | O(L·d²) + O(L²·d) |

Notation as in the paper: L = L_p + L_g (prompt plus generated); B = batch; d = hidden dimension; K = number of diffusion steps; G = block size; B_mem = peak sustainable memory bandwidth; P_max = peak FLOP/s `[sourced: Table 1 caption]`.

**How to read Table 1.**

- The "memory-bound" row is the bandwidth ceiling. For the DLM and block models the ceiling grows with B·L or B·G, which is how the AI grows with batch and length.
- The "compute-bound" row is flat at P_max for all three.
- The "generated tokens" row is where the paper's assumption shows. For the DLM and block models it writes B·L_g ≈ B·K, which holds only when K ≈ L_g, i.e., one token per step. That is the default in §4.2.3. Under confidence-aware parallel decoding K is much smaller than L_g, so the table does not describe the accelerated runs. The paper does not say this `[hypothesis: my reading; the text sets K ≈ L_g by default, §4.2.3]`.
- The FLOPs per token row for the DLM, O(L·d²) + O(L²·d), has no K. So the DLM per-token cost does not depend on the number of steps in the table. That is consistent with the assumption K ≈ L_g `[hypothesis: my reading]`.

**The AR analysis (§5.2.2, Eq. 5 and 6).** At batch 1 the AR's AI is the lowest of the three, so it is memory-bound. Its throughput is O(B_mem·B) / (O(d²) + O(L·d)) when L ≪ d, which grows with B, and O(B_mem)/(O(d²)+O(L·d)) when L ≫ d, which does not `[sourced: §5.2.2, Eq. 5]`. The paper's consequence for length is that throughput is flat for short L and falls for long L `[sourced: §5.2.2, Eq. 6]`. The paper's batch-size argument says that for L ≪ d the throughput grows linearly with B until the compute roof `[sourced: §5.2.2]`.

**The DLM analysis (§5.2.3, Eq. 7 to 9).** The DLM does a full-sequence forward per step, with per-step FLOPs O(B·L·d²) + O(B·L²·d) and per-step MOPs O(d²) + O(B·L·d) `[sourced: §5.2.3]`. Its AI is O(B·L) for L ≪ d and O(L) for L ≫ d (Eq. 7) `[sourced: §5.2.3, Eq. 7]`. Because the DLM's AI is high, it is compute-bound soon after it starts `[sourced: §5.2.3: "the arithmetic intensity of the DLM quickly exceeds the ridge point"]`. Throughput is then P_max / (per-step FLOPs), Eq. 9 `[sourced: §5.2.3, Eq. 9]`. That is flat in B (once compute-bound) and falls with L, because the per-step FLOPs grow with L and L² `[sourced: §5.2.3]`.

**The block-diffusion analysis (§5.2.4, Eq. 10).** Block diffusion's AI is O(B·G), which is higher than AR's for the same B, so it reaches the compute roof at a smaller batch than AR `[sourced: §5.2.4]`. Its throughput has the same form as AR's, with G where AR has one new token per step (each term carries a factor G), so AI at a given batch is larger by about a factor of G `[sourced: §5.2.4, Eq. 10; reading: hypothesis: my comparison of Eq. 5 and Eq. 10]`.

**The key interpretive point of §5.2.** The DLM has the highest FLOP/s of the three (it keeps the GPU busy), but its FLOPs per token are the largest, so its throughput is the lowest. Put another way, the DLM is busy, and much of that work does not add tokens `[hypothesis: my gloss on the paper's argument]`. The paper's summary: "Improving DLM efficiency requires reducing FLOPs per token while maintaining high arithmetic intensity" `[sourced: §5.2, Summary box after §5.2.4]`.

**Appendix A (estimated AI expressions).** Eqs. 11 to 13 give AI for each architecture with the constants restored `[sourced: Peng et al. 2025, App. A, Eqs. 11–13]`. Symbols: N = total parameters; B = batch; n_l = number of layers; n_h = number of attention heads; n_d = head dimension; α = FFN expansion ratio; L = sequence length; d = hidden size; G = block size `[sourced: App. A notation table]`. The equations, transcribed from the rendered page:

$$\text{AI}_{\text{AR}} = \frac{B\,N}{N + B\,n_l\,n_h\,n_d\,L} \qquad (11)$$

$$\text{AI}_{\text{Block}} = \frac{2B\,n_l\,(2Gd^2 + \alpha^2 G d^2 + LGd)}{N + 2B\,n_l\,d\,L + B\,n_l\,d\,G} \qquad (12)$$

$$\text{AI}_{\text{DLM}} = \frac{2B\,n_l\,(2Ld^2 + \alpha^2 L d^2 + L^2 d)}{N + B\,n_l\,d\,L} \qquad (13)$$

Three reading notes, all [hypothesis: my reading]:

- **Eq. 11 at batch 1** gives AI close to 1 when N dominates the denominator, which is the paper's claim that AR at batch 1 has AI ≈ 1 (Fig. 3). As B grows, AI rises toward N / (n_l·n_h·n_d·L), which falls as L grows. This explains why the longer 5-shot prompt has a lower AI ceiling.
- **The head term in Eq. 11 uses n_h (all heads).** If a model uses grouped-query attention, its KV cache has fewer heads than n_h, and Eq. 11 would overstate the KV traffic. Whether LLaMA-3.1-8B uses grouped-query attention is not in the paper. Check the model's configuration file before using this equation (§9).
- **The α² in Eqs. 12 and 13** looks suspicious. A feed-forward block with expansion ratio α has cost that scales with α, not α², under the usual convention. It may be a typo for α. The paper does not say. Flag as [hypothesis: possible typo]. Neither Figure 3 nor Figure 4 can be reproduced from these equations without the constants, which the paper does not give.

**Figure 3 (estimated AI against generation length).**

![Figure 3: estimated arithmetic intensity against generation length for the three models under 0-shot (a), 5-shot (b), and long generation (c), with the ridge at 153.02 FLOPs/Byte](figures/fig3-arithmetic-intensity-vs-generation-length.png)

*Figure 3 from Peng et al. 2025, arXiv 2510.18480, CC BY 4.0. Cropped from the PDF, content unchanged.*

**What it shows.** Log-scale AI (FLOPs/Byte) against generation length, with a dashed ridge at 153.02. `[sourced: Peng et al. 2025, Fig. 3 caption and labels]` The caption says these are the estimates from Appendix A, not profiler measurements. `[sourced: §5.2.1, "estimated values"]`

- **LLaDA (blue)**, 0-shot: about 90 at length 64, about 250 at 256, about 900 at 1024 and about 2,000 at 2048 (approximate reading). It crosses the ridge at roughly 150 tokens (the 128-token point is just below 153.02, the 256-token point is well above) (approximate reading). The 5-shot line starts higher, at about 800, and rises to about 2,500 at 2048 (approximate reading).
- **Fast-dLLM v2 (green)**: flat near 25 for all lengths, in both panels (approximate reading). It stays below the ridge.
- **LLaMA-3.1 (orange)**: flat near 1 for all lengths. At batch 1 it is strongly memory-bound.
- **(c) long generation**: LLaMA near 1 and Fast-dLLM v2 near 25, flat from 1k to 10k tokens.

**Why it matters.** The flat lines are what Eqs. 11 and 12 give at batch 1, as I read them: the AR AI is close to 1 whenever the KV term is small, and the block AI depends mainly on G (`[hypothesis: my reading]`). The paper's block expression, O(B·G), is consistent with a plateau near 25 for Fast-dLLM v2, but the paper does not give G for that model, so the value cannot be checked (§9).

**Figure 4 (estimated AI against batch size).**

![Figure 4: estimated arithmetic intensity against batch size for the three models under 0-shot (a) and 5-shot (b), with the ridge at 153.02 FLOPs/Byte](figures/fig4-arithmetic-intensity-vs-batch-size.png)

*Figure 4 from Peng et al. 2025, arXiv 2510.18480, CC BY 4.0. Cropped from the PDF, content unchanged.*

**What it shows.** Log-scale AI against batch size, 1 to 256, with the same ridge.

- **LLaDA**, 0-shot: about 200 at batch 1, rising to several thousand by batch 32 (approximate reading). It is above the ridge from the start (approximate reading). The 5-shot curve starts near 900 and reaches about 9,500 by batch 12 (approximate reading).
- **Fast-dLLM v2**, 0-shot: about 25 at batch 1, about 50 at batch 2, about 100 at 4, about 170 to 200 at 8, and about 1,500 at 128 (approximate reading). It crosses the 153.02 ridge between batch 4 and batch 8 in both panels (about 100 at 4, about 170 to 200 at 8). The 5-shot curve reaches about 650 at 128 (approximate reading).
- **LLaMA-3.1**, 0-shot: about 1 at batch 1, about 30 at batch 32, about 55 at 64 and about 100 at 128 (approximate reading), reaching the ridge at about batch 200 (approximate reading). 5-shot: about 110 at batch 256, staying below the ridge (approximate reading).

**The check the paper's own data invite.** The AR line in Figure 4 should be the batch scaling that Figure 2 shows. In Figure 2(a) the AR throughput is still rising at batch 64 to 128, but only slowly, from about 1,870 to about 2,010. Under the paper's own roofline, the AR workload at batch 128 is still memory-bound (its AI is still below the ridge in Figure 4a). A memory-bound workload should keep scaling with B, so the plateau is not what the roofline predicts. The paper does not discuss this. [hypothesis: the plateau may come from overhead, kernel efficiency, or memory pressure near OOM, none tested; see §9]

### 6.4 Acceleration, sequence length (§5.3.1, Figure 5)

![Figure 5: throughput against generation length at batch 1 for LLaDA, LLaMA-3.1 and Fast-dLLM v2, with LLaDA+dual cache, LLaDA+parallel, and Fast-dLLM v2+parallel added, under 0-shot (a) and 5-shot (b)](figures/fig5-acceleration-vs-generation-length.png)

*Figure 5 from Peng et al. 2025, arXiv 2510.18480, CC BY 4.0. Cropped from the PDF, content unchanged.*

**What it shows.** Batch 1, throughput (tokens/s) against generation length (64 to 1024), with six series: the baselines plus three accelerated versions. The text says "prefilling length" for this axis, but the axis is generation length `[sourced: §5.3.1, "prefilling length 256"; Fig. 5 axis: "Generation Length (tokens)"]`.

**Approximate readings (tokens/s, batch 1).** `[sourced: Peng et al. 2025, Fig. 5, approximate reading]`

| Gen. length | 0-shot: LLaDA+dual cache | 0-shot: LLaDA+parallel | 0-shot: Fast-dLLM v2+parallel | 0-shot: LLaMA (AR) | 5-shot: LLaDA+dual cache | 5-shot: LLaDA+parallel | 5-shot: Fast-dLLM v2+parallel | 5-shot: LLaMA (AR) |
|---|---|---|---|---|---|---|---|---|
| 64 | ~29 | ~66 | ~88 | ~58 | ~28 | ~18 | ~58 | ~53 |
| 128 | ~31 | ~74 | ~105 | ~61 | ~27 | ~22 | ~82 | ~54 |
| 256 | ~31 | ~80 | ~113 | ~62 | ~27 | ~27 | ~103 | ~55 |
| 512 | ~31 | ~79 | ~143 | ~61 | ~28 | ~35 | ~117 | ~56 |
| 1024 | ~30 | ~84 | ~173 | ~59 | ~24 | ~48 | ~142 | ~54 |

The Fast-dLLM v2 baseline (no acceleration) is also in the panel: about 47 to 49 tokens/s at 0-shot, and about 38 to 46 at 5-shot (approximate reading). The LLaDA baseline is in Figure 1 and is much lower (§6.1).

**What the paper concludes** `[sourced: §5.3.1, Main Results]`:

- Block diffusion with parallel decoding "consistently achiev[es] the fastest decoding performance across all sequence lengths and even outperforming the AR baseline," and the gain grows with length. The paper quotes "up to 3.1× speedup over the original configuration (i.e., 142.33 vs. 46.20 tokens/s)" `[sourced: §5.3.1]`.
- LLaDA+parallel "generally delivers higher throughput" than LLaDA+dual cache, except with 5-shot prompts and generation below 256 (`[sourced: §5.3.1]`; matches the readings above).
- LLaDA+parallel peaks around 80 tokens/s at 256 (0-shot) and can surpass AR "at moderate lengths." In 5-shot it "remains slightly below AR" `[sourced: §5.3.1]`. The readings agree.
- LLaDA+dual cache "reaches its steady performance early and maintains a nearly constant throughput (around 30 tokens/s)" `[sourced: §5.3.1]`.

**Two checks on the "3.1×" statement.** (1) The figures "142.33 vs. 46.20" match the **5-shot** panel at generation length 1024, read from the figure as about 142 vs. about 46 `[sourced: Fig. 5b, approximate reading]`. The paper does not say which panel it refers to. (2) In the **0-shot** panel at 1024, the same comparison reads about 173 vs. about 49, a ratio of about 3.5 `[sourced: Fig. 5a, approximate reading; hypothesis: my arithmetic]`. So "up to 3.1×" is not the largest ratio visible in Figure 5. The paper's "up to" wording and the panel it quotes disagree. This is listed in §9.

**Interpretation of the mechanism.** The paper: the speedup comes from "generat[ing] multiple high-confidence tokens simultaneously within each forward pass, effectively reducing the number of decoding steps" `[sourced: §5.3.1]`. That is the parallel mechanism of §3.10. With dual cache alone (no parallel), the LLaDA rate stays near 30 tokens/s, which is below the AR baseline. So the cache alone does not close the gap at batch 1 `[sourced: Fig. 5, approximate reading; hypothesis: my reading of the two curves]`.

### 6.5 Acceleration, batch size (§5.3.2, Figure 6)

![Figure 6: throughput against batch size for the baselines and the accelerated variants under 0-shot (a) and 5-shot (b)](figures/fig6-acceleration-vs-batch-size.png)

*Figure 6 from Peng et al. 2025, arXiv 2510.18480, CC BY 4.0. Cropped from the PDF, content unchanged.*

**What it shows.** Six series against batch size, with the same models and settings as §5.1.2 (prompts 40 and 920 tokens, generation 256). The Fast-dLLM v2 and LLaMA series are the same curves as in Figure 2.

**Approximate readings** `[sourced: Peng et al. 2025, Fig. 6, approximate reading]`:

- **Fast-dLLM v2 + parallel (block, accelerated).** 0-shot: about 110 at batch 1, about 160 at 2, about 225 at 4, about 250 at 8, about 290 by 24 to 32, about 305 at 64 and about 335 at 128. 5-shot: about 103 at batch 1, about 135 at 2, about 150 at 4, about 145 at 8, about 160 from 24 to 64, about 175 at 128.
- **LLaMA (AR).** 0-shot: about 60 at batch 1, about 230 at 4, about 400 at 8, about 720 at 16, about 1,190 at 32, about 2,010 at 128. 5-shot: about 55 at batch 1, about 90 at 2, about 150 at 4, about 225 at 8, about 358 at 32, about 425 at 128.
- **LLaDA + dual cache.** 0-shot: about 30 at batch 1 (it agrees with Fig. 5a at length 256, about 31), about 75 at 4, about 100 at 8, then roughly flat at about 110 to 120 from 12 to 32. 5-shot: about 28 at batch 1, about 54 at 4, about 60 at 8, about 63 at 12 (ends at 12, OOM beyond).
- **LLaDA + parallel.** 0-shot: falls from about 80 at batch 1 to about 40 to 50 at batch 8 to 32. 5-shot: about 18 at batch 1, about 14 at 8, ending at batch 8.
- **LLaDA (baseline).** 0-shot: about 20 to 30, flat to batch 32. 5-shot: about 5 to 8, flat to batch 8.

**What the paper concludes** `[sourced: §5.3.2, Main Results and Summary]`:

- "Across all batch sizes, the benefit of block diffusion with the parallel strategy gradually diminishes as the batch size increases, at which point the AR model becomes more efficient." Block diffusion with parallel decoding wins "when the batch size is small (e.g., batch size of 2 for 5-shot and batch size of 4 for 0-shot)."
- "+dual cache consistently improves throughput with larger batch sizes and generally outperforms +parallel." Its advantage in 0-shot appears only above batch 2.
- "+parallel steadily decreases as the batch size grows."

**The crossover, read from the figure.** Fast-dLLM v2 + parallel is above LLaMA at batch 1 and 2 in both panels, roughly level at batch 4 (0-shot: about 225 vs. 230; 5-shot: about 150 vs. 150), and below from batch 8 (approximate reading). The paper's text places the crossover at batch 4 (0-shot) and batch 2 (5-shot), which is consistent with these readings within the precision of a plot. `[sourced: Fig. 6, approximate reading; consistent with §5.3.2]`

**Which configuration wins where (approximate reading):** the table below combines Figures 5 and 6.

| Configuration | Batch 1, 0-shot | Batch 1, 5-shot | Crossover against AR | Source |
|---|---|---|---|---|
| Fast-dLLM v2 + parallel vs. LLaMA | Wins (about 110 vs. 60) | Wins (about 103 vs. 55) | Batch 4 (0-shot), batch 2 to 4 (5-shot) | Fig. 5, Fig. 6, approximate reading |
| LLaDA + parallel vs. LLaMA | Wins at all lengths in 0-shot (about 80 vs. 62 at 256); loses in 5-shot (about 27 vs. 55 at 256, about 48 vs. 54 at 1024) | Loses at all lengths | Already below AR at batch 2 | Fig. 5, Fig. 6, approximate reading |
| LLaDA + dual cache vs. LLaMA | Loses (about 30 vs. 60) | Loses (about 25 to 31 vs. 54 to 56) | Stays below AR in the panels | Fig. 5, approximate reading |
| LLaDA (baseline) vs. LLaMA | Loses (about 9 to 38 vs. 57 to 62) | Loses (about 3 to 9 vs. 52 to 55) | Always below AR | Fig. 1, approximate reading |

**What it means.** The acceleration results are a batch-1 result. Parallel decoding helps the block model at batch 1 and 2 to 4. Dual cache helps LLaDA more at larger batches, but it stays far below AR. The paper's conclusion: "these acceleration strategies are most effective when the batch size is set to one, but show marginal benefits as the batch size grows" `[sourced: §5.3.2, Summary]`.

---

## 7. The paper's conclusions and recommendations

**Conclusions the paper states.**

- "AR models generally achieve higher throughput, while DLMs consistently lag" (Abstract). The "consistently" applies to default implementations (§5.1, Summary).
- Acceleration "mainly offer[s] gains at small batch sizes, with their benefits diminishing upon scaling" (Abstract; §5.3.2).
- "The higher arithmetic intensity of DLMs enables more effective utilization of GPU computational resources, resulting in higher FLOPs than AR models of comparable scale," but FLOPs per token make the throughput lower (§5.2, Summary box after §5.2.4).
- In the conclusion, the paper says "existing evaluations remain limited in scope and consistency" and calls its work "a preliminary investigation" (§7).

**Recommendations and future directions** (§3 and §6).

1. **A comprehensive benchmark for DLM efficiency** with fair infrastructure, varied settings and standardized metrics (§6, "Comprehensive Benchmark"). `[sourced: §6]`
2. **Mature inference infrastructure for DLMs,** comparable to vLLM (§6, "Inference Infrastructure"). `[sourced: §6]`
3. **Lower FLOPs per token**, both per forward (better caching, sparse or linear attention) and per generation (fewer steps through distillation). The paper says the two effects "could lead to multiplicative improvements." `[sourced: §6, "Optimization for Computational Efficiency"]`
4. **Variable-length generation,** so the model can allocate computation to each sample's difficulty (§6, "Variable-Length Generation"). `[sourced: §6]`
5. **Adaptive decoding and masking policies,** driven by "token confidence, entropy, or contextual coherence" (§6, "Decoding and Sampling Strategies"). `[sourced: §6]` This is close to what our planners do.
6. **Integration of AR and DLM,** for example guidance from an AR model during denoising (§6, "Integration"). `[sourced: §6]`
7. **Applications** where DLMs may be useful: on-device or low-concurrency settings, and structured or non-sequential generation (§6, "Applications"). The paper argues these from the batch-size results, but does not test them. `[sourced: §6; hypothesis: the paper's argument, not tested here]`

---

## 8. Limitations

### 8.1 Stated by the paper

- **One dataset.** GSM8K only, with 100 sampled examples for all performance runs. `[sourced: §4.2.2, §5.1.1]`
- **No accuracy numbers.** The paper says it "verif[ied] that the accuracy remains aligned with the original models" for the accelerated settings, but reports no accuracy values. `[sourced: §4.2.3]`
- **One GPU, one dtype, one framework.** A800 80 GB, FP16, Hugging Face Transformers with SDPA. `[sourced: §4.2.1]`
- **The analysis is asymptotic.** Table 1 and Appendix A give orders of magnitude, not constants. The AI figures are estimates. `[sourced: Table 1 caption; §5.2.1]`
- **The DLM's K ≈ L_g default** is the case the analysis assumes. Parallel decoding is a different case. `[sourced: §4.2.3, §5.2.1]`
- **Hardware constants not stated.** Peak FLOP/s, bandwidth and the 153.02 ridge's derivation are not given. `[not stated]`
- **Repeats and variance.** Not reported. `[absence; §4.2, §5.1]`

### 8.2 Our observations (not the paper's claims)

- **The batch-1 claims cannot be transferred to our hardware without a check.** The paper's batch-1 gain for block diffusion depends on A800 and on the Fast-dLLM v2 model. Our GPU is a laptop RTX 4050 today and a shared RTX 4090 for the team's runs `[sourced: AGENTS.md, "one shared RTX 4090"; dev-machine memory note for the laptop GPU]`.
- **The 5-shot batch sweep may be outside the paper's own "L ≪ d" assumption.** The paper says "in our evaluation setting... the condition L ≪ d holds" `[sourced: §5.2.2]`. In the 5-shot sweep, L = 920 + 256 = 1,176 tokens. Whether that is much smaller than d depends on the hidden size d, which the paper does not state. For an 8B-class model, d is typically several thousand, so 1,176 may not be much smaller than d. `[hypothesis: my reading; d not stated]`
- **The AR baseline is plain eager transformers code.** Peng et al. did not use an optimized engine for AR either. Their AR numbers are therefore not best-case AR numbers. `[sourced: §4.2.1; hypothesis: that this is a weak baseline for a serving claim]`
- **Forced continuation affects the comparison.** See §5.6. `[hypothesis]`

---

## 9. Discrepancies and open questions

Each item says what the paper says, what the figure or equation shows, and what is still open. Items marked [hypothesis] are our readings, not checked.

1. **The "up to 3.1×" speedup.** The text says block diffusion with parallel decoding reaches "up to 3.1× speedup over the original configuration (i.e., 142.33 vs. 46.20 tokens/s)" `[sourced: §5.3.1]`. The numbers match the 5-shot panel at 1024 (approximate reading). The 0-shot panel at 1024 reads about 173 vs. about 49, about 3.5 times (approximate reading). The paper does not say which panel it quotes, so "up to 3.1×" does not match the largest ratio in Figure 5. **Open:** which panel and which length the 3.1× came from. Check the raw data if the authors release it.
2. **Table 1 assumes one token per step.** The DLM and block rows of "Generated tokens" use K ≈ L_g. The accelerated runs have K < L_g. The paper's analytical model therefore does not cover the accelerated runs, and it does not say so. `[hypothesis: my reading]`
3. **Eqs. 12 and 13 have α².** The FFN term is written with α², which looks like a typo for α. The paper does not say. `[hypothesis: possible typo]` **Open:** the authors' intention. Until then, do not use the equations for numbers.
4. **Eq. 11 uses n_h for the KV cache.** If a model uses fewer KV heads than attention heads (grouped-query attention), Eq. 11 overstates the KV traffic. The paper does not state the head counts. `[hypothesis]` **Open:** check LLaMA-3.1-8B's configuration (number of KV heads) before any calculation with Eq. 11.
5. **The AR throughput plateau.** The text says AR "keeps increasing" with batch size (§5.1.2). Figure 2(a) shows the AR throughput nearly flat from batch 64 to 128 (about 1,870 to about 2,010). Figure 4(a) puts the AR AI below the ridge in that range (approximate reading). The roofline argument in §5.2 would predict continued growth until the ridge. The paper does not explain the plateau. `[hypothesis: possible causes not tested: overhead, kernel efficiency, memory pressure]`
6. **Batch list versus plots.** The text lists batch sizes 1, 2, 4, 8, 16, 20, 24, 32 and 64 (§5.1.2). Figures 2 and 6 also show points at 12, 28 and 128, and the axes extend to 128. `[sourced: §5.1.2; Figs. 2, 6, reading]`
7. **Generation lengths.** §4.2.2 and §5.1.1 say generation lengths 64 to 2048. Figure 1(c) and Figure 3(c) extend to 10k for AR and block diffusion only. The text does not describe these settings (prompt length, batch, number of examples). `[sourced: §4.2.2, §5.1.1; Figs. 1c, 3c]`
8. **"Prefilling length" in §5.3.1.** The text says "around 80 tokens/s at prefilling length 256." The figure's axis is generation length (Figure 5). `[sourced: §5.3.1; Fig. 5 axis]`
9. **Fig. 1(c) omits LLaDA.** The paper gives no reason `[sourced: Fig. 1c; not stated]`. Figure 1(a) shows LLaDA at about 5 tokens/s at 2048, so a 10k run would be very slow `[hypothesis: my reading]`. That may be the reason, but the paper does not say so.
10. **The 13.7× claim in the Introduction.** The paper cites "LLaMA3-Instruct-8B... 13.7× greater than that of LLaDA-Instruct-8B on evaluation benchmarks" from a different paper (reference [4], arXiv 2508.09192) `[sourced: §1, citing [4]]`. Peng et al. did not measure it. Quote it as reported by [4] only.
11. **The ridge of 153.02 FLOPs/Byte.** Printed on Figures 3 and 4. The derivation (peak FLOP/s and bandwidth of the A800) is not in the paper. `[not stated]` **Open:** check the A800 datasheet values and reproduce the number before using it. Do not use a ridge from another GPU.
12. **Accuracy "aligned" but not reported.** `[sourced: §4.2.3]` **Open:** we cannot tell whether acceleration costs quality in this paper. Kim et al. state that naive step reduction causes "severe accuracy drops" (`[sourced: Kim et al. 2025, App. C]`), without the confidence-based methods used here. Peng et al. do not give the numbers that would show the cost of their settings.
13. **The critique of the field versus the paper's own scope.** The paper names scope and infrastructure as problems and then uses one dataset, one GPU and one framework (§4.4 of this note). `[sourced: §1, §4.2; reading]` This is not an error, but readers should not treat the paper's results as a complete efficiency benchmark.
14. **Issue #12's reading of this paper.** Issue #12 says AR "has higher throughput than full and block diffusion in almost every setting they test" `[sourced: issue #12 body, "Context"]`. The paper's own text supports this for default implementations (§5.1). With acceleration, block diffusion with parallel decoding beats AR at batch 1 to 4 (§5.3.2). The issue's wording should say "default implementations" or cite §5.3.2 as the exception. `[hypothesis: my reading]`
15. **Issue #12's reading of §3.** Issue #12 says the paper recommends "reporting FLOPs per token next to throughput" `[sourced: issue #12 body]`. The paper suggests "standardized metrics... [e.g.] FLOPs per token or throughput under fixed resource constraints" `[sourced: §3]`. It is a suggestion, not a recommendation to report both. `[hypothesis: my reading]`
16. **Prefill policy.** Whether the timer includes prefill is not stated (§3.1). `[not stated]`
17. **Repeats, seeds and error bars.** Not stated. `[not stated]`
18. **Fig. 5b vs. Fig. 6b disagree for one series.** LLaDA+parallel, 5-shot, generation length 256, batch 1 reads about 27 in Fig. 5b but about 17 in Fig. 6b (approximate readings). The other series that appear in both agree. The paper does not explain the gap (different run or different prompt length is possible). `[sourced: Figs. 5b, 6b, approximate reading; hypothesis: cause]`
19. **AR scaling, text vs. text.** §5.2.2 says AR throughput levels off once compute-bound, while §5.1.2 says AR "keeps increasing". `[sourced: §5.1.2, §5.2.2]`

---

## 10. Implications for our project

Every item below is a [hypothesis], because the paper does not study our planners, our models in Spanish, or our hardware.

1. **Batch size must be a dimension of our speed comparison.** The paper's central batch result (AR wins at large batch; DLM is flat) matches the claim in issue #12. Stage 2 should report at least batch 1 and the largest batch that fits. [hypothesis]
2. **Our `threshold` count rule is the paper's parallel decoding.** The paper's results suggest its gain will shrink with batch size. Because our rule reveals a variable number of positions per step, each sequence in a batch may finish after a different number of steps, and the batch waits for the slowest one. The paper does not test this `[hypothesis: my reading, the same point issue #12 states as a hypothesis]`.
3. **Tokens per forward (TPF) is a measurable quantity in our loop.** The paper names TPF but reports none. We can report TPF for each planner directly from the decode loop, which is a useful quantity the paper does not give `[hypothesis]`. It is NFE-derived, so it is a count and not a timing.
4. **FLOPs per token is an analytical quantity.** If we report it, it must be labelled as estimated, with its formula and constants. We cannot measure it with a profiler in the current setup `[hypothesis]`.
5. **The forced-length mode is a control, not a deployment result.** Our `--fixed-length` mode reproduces the paper's setting. Our default mode is closer to real use. Both must be labelled (§5.6, §11).
6. **Quality must sit next to speed.** The paper reports speed without accuracy. Our protocol should not repeat that gap (§11). `[hypothesis]`

---

## 11. What our AR-vs-dLLM speed protocol should copy from this paper

All items are [hypothesis]. Each one ties to something in the repo.

**Copy.**

1. **One environment for every model, with the same attention kernel.** The paper uses one Conda environment and SDPA for all three models `[sourced: §4.2.1]`. Our `speed_ar.py` uses HF eager with SDPA `[measured: [2026-10-28-ar-laptop-smoke](../../../vault/30-experiments/2026-10-28-ar-laptop-smoke.md), "HF eager con sdpa"]`. The dLLM side must use the same environment and the same dtype.
2. **The same dtype across the pair.** The paper uses FP16 `[sourced: §4.2.1]`. Our laptop run used bf16 `[measured: the same note, "bf16"]`. The protocol must fix one dtype for every model in a pair, and report it. Do not compare an FP16 dLLM with a bf16 AR.
3. **Two sweeps: generation length and prompt length.** The paper sweeps both, with 0-shot and 5-shot prompts `[sourced: §5.1.1]`. Our h001 smoke runs use `max_new_tokens` 256 `[measured: [2026-10-26-h001-smoke](../../../vault/30-experiments/2026-10-26-h001-smoke.md)]`. The protocol needs at least one long-prompt setting. The paper's 920-token 5-shot prompt is one choice `[sourced: §5.1.2]`.
4. **A batch ladder up to the point of OOM, and the OOM point reported.** The paper's ladder is 1, 2, 4, 8, … and it marks OOM `[sourced: §5.1.2, Figs. 2 and 6]`. Our `speed_ar.py` already does this: it doubles the batch and stops at the first OOM `[measured: scripts/speed_ar.py docstring, "stops cleanly at the first OOM"]`. Copy it for both models in a pair.
5. **Report both modes, each labelled.** Fixed-length (the paper's rule) and natural-stop (our default). Use fixed-length for the controlled comparison and natural-stop for user-facing claims `[hypothesis]`.
6. **Report acceleration variants separately, with their settings.** The paper treats dual cache and parallel decoding as separate methods, and reports them in separate series `[sourced: §5.3]`. Our planners should be reported the same way, with the threshold or factor value and the grouping rule stated.
7. **Report the number of forward passes next to the time.** NFE is counted in our decode loop (AGENTS.md). The paper reports only time. Reporting NFE with time lets a reader check the forward-pass count against the time per forward `[hypothesis]`.
8. **A sanity check against the memory bound at batch 1.** At batch 1 an AR model reads all its weights per token, so throughput is at most bandwidth divided by the bytes of weights read per token `[hypothesis: my arithmetic; the paper states the memory-bound regime but gives no bandwidth]`. With the GPU's datasheet bandwidth (to be checked), a measured batch-1 number far below that bound points to overhead rather than memory. Our laptop note raises the overhead hypothesis without testing it `[measured: 2026-10-28-ar-laptop-smoke, "hipótesis: no medido"]`.

**Do not copy.**

1. **Speed with no quality numbers.** The paper reports speed and says accuracy was verified, without numbers (§8.1). Every speed point in our protocol gets a quality number next to it, as issue #12 asks.
2. **A plain-eager AR baseline as the only baseline.** The paper's AR is plain Hugging Face code. Issue #12's point 4 asks for a strong AR baseline. The paper does not provide one. Our protocol should state which AR baseline it uses (plain KV cache, an engine, or speculative decoding), or say "out of scope" with a reason, as issue #12 allows.
3. **Single runs with no spread.** The paper reports no repeats. Our laptop run used 3 repeats and 2 warmup generates `[measured: 2026-10-28-ar-laptop-smoke, "3 repeticiones"]`. Keep that, and report the spread.
4. **The 3.1× figure as a bare claim.** Quote it only as "reported by Peng et al., 142.33 vs. 46.20 tokens/s; it matches the 5-shot panel at generation length 1024 (approximate reading)". The same figure shows a larger ratio in the 0-shot panel (§9, item 1). It is not our result.

**Add beyond the paper.**

1. **Per-request latency** (p50, p90) next to aggregate tokens/s. The paper reports only aggregate throughput (§3.3). Our speed script reports both `[measured: 2026-10-28-ar-laptop-smoke]`.
2. **A prefill policy, stated.** Include prefill in the timer, or report prefill separately, and say which.
3. **The GPU state.** The 4090 is shared by four people (AGENTS.md). Record whether the GPU was exclusive during each run (nvidia-smi before and after). The paper runs on one GPU and does not mention sharing, so this check is ours alone `[hypothesis]`.
4. **Model architecture constants from the configs.** Read the hidden size, layer count, head counts and FFN ratio from each model's configuration file, and compute the analytical AI and FLOPs per token from them, labelled as estimates. The paper does not give these constants (§5.7). The ridge comes from the GPU's datasheet, checked against NVIDIA's documentation, not from memory.

**The blocking gap for a Peng-style comparison.** As of this note, our repo has no batched, uninstrumented dLLM timing path. `scripts/speed_ar.py` says so in its docstring: the dLLM decode loop "is instrumented (CUDA sync at every forward) and batch 1, so no dLLM speed is measured here and no dLLM-vs-AR number comes out of this script." `src/dllm_planners/speed/` contains only the AR module `[measured: repo files, scripts/speed_ar.py docstring; src/dllm_planners/speed/ar.py]`. So:

- Any dLLM number from the trace loop is not comparable with the AR number from `speed_ar.py`. The two time different things: one syncs at each forward, and the other syncs once around the whole call.
- A Peng-style batch sweep for the dLLM does not exist yet. Building it is a prerequisite for the comparison, and it needs the same timing rules as the AR side (sync points, prefill policy, dtype, fixed or natural length).

---

## 12. Glossary

- **AI (arithmetic intensity):** FLOPs divided by bytes moved. High AI means much computation per byte fetched.
- **Aggregate throughput:** total generated tokens across the batch divided by wall-clock time.
- **Block diffusion:** autoregressive across blocks, diffusion-like inside each block. Here: Fast-dLLM v2-7B.
- **Compute-bound / memory-bound:** a workload is limited by peak FLOP/s (compute-bound) or by memory bandwidth (memory-bound), depending on whether its AI is above or below the ridge.
- **Confidence-aware parallel decoding:** reveal every masked position whose top probability exceeds a threshold, in one step.
- **Dual cache:** an approximate KV cache for diffusion models, covering the prefix and the suffix (Fast-dLLM), used here for LLaDA.
- **FLOPs per token:** analytical total FLOPs of a generation divided by the generated tokens (Eq. 4).
- **Forced continuation:** running an AR model past its `<eos>` to a fixed length.
- **FP16 / bf16:** 16-bit floating-point formats. The paper uses FP16; our laptop run used bf16.
- **GSM8K:** a grade-school math word-problem benchmark. The paper uses 100 sampled examples.
- **KV cache:** stored keys and values of earlier tokens, so they are not recomputed.
- **Memory-bound at batch 1:** AR decoding at batch 1 reads all weights per token and does little arithmetic per byte.
- **NFE:** number of forward passes. Our term (AGENTS.md); the paper does not use it.
- **OOM:** out of memory.
- **Prefill:** the forward pass over the prompt.
- **Ridge point:** the AI at which the compute and bandwidth ceilings meet, P_max / B_mem.
- **Roofline model:** a plot of attainable performance against AI, with a bandwidth slope and a compute ceiling.
- **SDPA:** PyTorch's `scaled_dot_product_attention`, the attention kernel the paper uses for all models.
- **TPF (tokens per forward):** tokens revealed per forward pass.
- **0-shot / 5-shot:** the prompt has no or five worked examples before the question.

---

## 13. Discussion questions for the team

1. The paper's batch-1 gain for block diffusion depends on confidence-aware parallel decoding. Would our `threshold` rule give the same gain, or does it reveal positions differently? What would show it?
2. If our protocol reports both fixed-length and natural-stop speed, which one goes in the headline? What does each one tell a reader?
3. The paper says AR has the highest throughput under default settings. Should our Stage 2 claim be about default implementations, accelerated ones, or both?
4. How do we measure per-request latency in a batch, when all requests finish together?
5. Should we compute the analytical AI and FLOPs per token for our models at all? If yes, which constants do we source, and from where?
6. The paper names variable-length generation as an open problem. Does our planner work on it? If so, how does the forced-length rule affect our comparison?

---

## 14. Verification checklist

Checked by agents only. `verified_against_pdf` stays `false` until a human checks it.

- [x] Full text read: main body (§1 to §7), references, and Appendix A (Eqs. 11 to 13).
- [x] License checked: CC BY 4.0, from the arXiv abstract page's HTML (`licenses/by/4.0/`, "view license"), 2026-10-31.
- [x] Table 1 and Eqs. 11 to 13 transcribed from the rendered PDF, not the text extraction.
- [x] Figures 1 to 6 cropped from the PDF and re-read to check that each shows its plot and nothing else.
- [x] Numbers in the text checked against the figures where the paper gives them (for example 75% and 50% in §5.1.1; the 3.1× pair in §5.3.1, which does not match the 0-shot panel).
- [x] Kim et al. statements in §2 and §3.5 checked in the Kim PDF (`literature/pdfs/2510.04146-perf-characterization-dlm-vs-arm.pdf`), not in the Kim summary.
- [x] Second-agent review against the PDF (README step 2): done 2026-10-31 (Sonnet, high effort); its fixes were applied, except a recalled-from-memory A800 datasheet value, which was left out.
- [ ] Human review of every `[sourced]` and `[hypothesis]` label. Required before any of this feeds a decision or the paper.
- [ ] Approximate readings from Figures 1 to 6 re-read by a person, with the plot at full size.
- [ ] §9 item 1 (the 3.1× pair): check which panel and length the authors used, if the data are released.
- [ ] §9 items 3 and 4 (Eqs. 12–13 α², Eq. 11 KV heads): check the authors' intent and the LLaMA-3.1-8B configuration.
- [ ] §9 item 11 (ridge 153.02): reproduce it from the A800 datasheet values, or drop it.
