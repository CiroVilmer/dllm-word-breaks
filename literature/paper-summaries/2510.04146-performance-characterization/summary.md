---
type: paper
status: draft
created: 2026-10-31
updated: 2026-10-31
author: ciro
written_by: claude-code
tags: [paper, summary, performance, roofline, arithmetic-intensity, kv-cache, batch, ar-vs-dlm, issue-12]
stage: 2
source: "Kim et al. (2025): Beyond Next-Token Prediction: A Performance Characterization of Diffusion versus Autoregressive Language Models. arXiv:2510.04146v2. https://arxiv.org/abs/2510.04146"
arxiv_id: "2510.04146"
verified_against_pdf: false
related: ["[[llada-8b]]", "[[fast-dllm-v1]]", "[[nfe]]", "[[count-rule]]", "[[fertility]]", "[[stage-2-efficient-planners]]", "[[open-questions]]", "[[2026-10-28-ar-laptop-smoke]]", "[[2026-10-27-ar-baselines-harness]]", "[[2026-10-26-h001-smoke]]", "[[2026-10-17-compute-accounting]]", "[[ADR-0007-claims-and-evidence]]", "[[glossary]]"]
---

# Kim et al. (2025): performance characterization of diffusion vs. autoregressive LMs

> **No human review yet.** An agent (Claude Code) wrote this summary from a full read of the PDF (11 pages, arXiv v2). A second agent reviewed it against the PDF and its fixes were applied; a human review is still pending. No conclusion here has been checked by a person.

Claim markers used in this note:

- `[sourced: Kim et al. 2025, §x / Fig. y]` or `[sourced: Kim et al. 2025, Table x]`: stated by the paper in the given section, figure or table. Values read off a plot's axes are marked `[sourced: Kim et al. 2025, Fig. y, approximate reading]`.
- `[measured: link]`: our own measurement, with a link to the experiment note.
- `[hypothesis]`: our interpretation, not verified. Derived arithmetic is marked `[hypothesis: my calculation]`.

---

## 1. Record

| Field | Value |
|---|---|
| Title | Beyond Next-Token Prediction: A Performance Characterization of Diffusion versus Autoregressive Language Models |
| Authors | Minseo Kim (Seoul National University); Coleman Hooper, Aditya Tomar, Chenfeng Xu (UC Berkeley, UT Austin); Mehrdad Farajtabar (Apple); Michael W. Mahoney (UC Berkeley, ICSI, LBNL); Kurt Keutzer (UC Berkeley); Amir Gholami (UC Berkeley, ICSI) |
| Date | Version read: **v2, 15 December 2025**. v1 is dated 5 October 2025 (per [literature/README.md](../../README.md), section 4.D). |
| Link | https://arxiv.org/abs/2510.04146. Local PDF: `literature/pdfs/2510.04146-perf-characterization-dlm-vs-arm.pdf` (git-ignored). |
| License | **CC BY 4.0.** The arXiv abstract page links "Rights to this article" to `licenses/by/4.0/`; checked 2026-10-31. |
| Venue | None. The first page says "Preprint". |
| Paper type | Empirical and analytical characterization study. **It does not propose a new method.** It combines an asymptotic table of FLOPs, bytes moved and arithmetic intensity (Table 1), a roofline model (Fig. 2) and GPU profiling (Figs. 1, 3, 4, 5). |
| Models | LLaMA-3-8B-Instruct (ARM) and LLaDA-8B-Instruct (DLM). For block-wise DLM with KV cache, the authors use the "dual cache" variant from Fast-dLLM, because original LLaDA does not support KV caching. `[sourced: Kim et al. 2025, §3.1]` |
| Hardware | RTX A6000 (48 GB), FP16, PyTorch/CUDA, unless otherwise stated `[sourced: §3.1]`. The batch-size experiments (§3.5, Fig. 4) run on an A100 80 GB. Fig. 5 (Appendix C) does not state its hardware. |
| Quality benchmarks | GSM8K (4-shot, exact match) and HumanEval (0-shot, pass@1), appearing only in Appendices B and C `[sourced: Tables 2 and 3]`. |
| Why we read it | Issue #12 cites this paper as "abstract only" (see the body of issue #12). This note is the full read. |

---

## 2. The question and why it matters for our project

**The paper's question.** Diffusion language models (DLMs, such as LLaDA) produce several tokens per step, so in principle they should use a GPU better than an autoregressive model (ARM), which produces one token per step. Does that translate into real performance? The authors look at three axes: context length, number of diffusion steps, and batch size `[sourced: Kim et al. 2025, §1 p.1-2]`.

**Short answer from the paper.** A naive DLM (no cache, bidirectional attention) scales poorly with context. A block-wise DLM with approximate KV cache scales like an ARM. At large batch, the ARM has higher throughput. For an open DLM to beat an ARM on latency, the number of sampling steps must come down `[sourced: Kim et al. 2025, Abstract and §4 p.6-7]`.

**Why it matters for us.**

1. **Issue #12** asks us to compare dLLMs and ARs on quality against wall-clock speed, as a curve rather than a single point. This paper shows what has to be fixed (batch, cache, length, GPU) before a measurement means anything.
2. **Our planners count forward passes (NFE).** The paper names two bottlenecks for open DLMs: poor scaling with context and the high cost of iterative refinement, i.e. the number of diffusion steps K `[sourced: §4 p.6-7]`. The count rules `threshold` and `factor` are the adaptive way to lower K. That is the central link to our project.
3. **Our AR run on the laptop** shows throughput rising with batch size `[measured: [2026-10-28-ar-laptop-smoke](../../../vault/30-experiments/2026-10-28-ar-laptop-smoke.md)]`. This paper gives a frame for reading that shape, although the models and hardware are not comparable.

**Limits of applicability.** The paper uses LLaDA-8B, English, and GSM8K/HumanEval. It does not study planners, languages other than English, or adaptive count rules; it uses a fixed K, or K = Lg. What we can take from it is a performance framework, not a result about planners in Spanish.

---

## 3. Concepts needed to read the paper

This section explains what the paper takes for granted. The numbers in the examples are simple arithmetic. Where a paper value appears, I say so.

### 3.1 FLOPs and bytes moved

- **FLOP**: one floating-point operation (one multiply or one add). A dot product of length $n$ takes about $2n$ FLOPs (n multiplies and n adds).
- **Bytes moved (MOPs)**: bytes read and written from GPU memory (HBM). In inference, the dominant traffic is usually reading the **weights** and the **KV cache**.

**Example (arithmetic).** A linear layer $n \times n$ in FP16 (2 bytes per element) applied to one input vector (batch 1):

- FLOPs: $2n^2$ (one multiply and one add per weight).
- Bytes: $2n^2$ to read the weight matrix. The input vector is negligible.

### 3.2 Arithmetic intensity (AI)

AI is FLOPs divided by bytes moved: how much computation you do per byte fetched from memory. The paper defines it as AI = #FLOPs / #Bytes moved ≈ #FLOPs / #MOPs `[sourced: Kim et al. 2025, §2 p.3]`.

**Example (arithmetic).** For the layer above:

- Batch 1: AI = $2n^2 / 2n^2 = 1$ FLOP/byte. **It does not depend on $n$.** A single-token decode in FP16 has AI ≈ 1.
- Batch $B$: FLOPs = $2Bn^2$, bytes ≈ $2n^2$ (the weights are read once for the whole batch). AI ≈ $B$.

This is the paper's core intuition: **at batch 1, a decode step reads every weight to produce one token and leaves most of the compute idle** `[sourced: Kim et al. 2025, §2 p.3, §3.2 p.4; arithmetic]`.

### 3.3 Roofline and the ridge point

The **roofline model** is a log-log plot with two ceilings. The sloped ceiling is memory bandwidth (performance = AI × bandwidth). The flat ceiling is peak compute. Attainable performance is the minimum of the two:

$$\text{Attainable performance} = \min(\text{peak compute},\ \text{AI} \times \text{memory bandwidth})$$

The **ridge point** is where the two ceilings meet:

$$\text{AI}_{\text{ridge}} = \frac{\text{peak compute}}{\text{peak memory bandwidth}}$$

For the **RTX A6000** in the paper (Appendix A): peak dense FP16 of 154.8 TFLOP/s and bandwidth of 768 GB/s, giving a ridge of **201.6 FLOP/byte** `[sourced: Kim et al. 2025, App. A p.10]`. The appendix computes the peak as 84 SMs × 4 Tensor Cores/SM × 128 FMA/(cycle·Tensor Core) × 1.8 GHz × 2 FLOP/FMA = 154.8 TFLOP/s `[sourced: App. A]`.

- AI below the ridge: **memory-bound**. Memory sets the time; spare compute is wasted.
- AI above the ridge: **compute-bound**. Compute sets the time.

### 3.4 Memory-bound vs. compute-bound

- **Memory-bound**: the GPU waits for memory. Adding FLOPs for free does not lower time. What lowers time is moving fewer bytes or reusing each byte in more operations.
- **Compute-bound**: the GPU is busy calculating. What lowers time is doing fewer FLOPs.

The paper uses this criterion to place each phase `[sourced: §2 p.3]`. An important caveat: **high AI does not mean fast.** A naive DLM has high AI because it does many FLOPs, but many of those FLOPs are redundant. See §5.3.

### 3.5 Prefill vs. decode

- **Prefill**: processes all prompt tokens ($L_p$) in one pass. These are matrix-matrix products (GEMM). Lots of parallelism, high AI, usually compute-bound.
- **Decode**: produces one token per pass. These are matrix-vector products (GEMV) against the KV cache of everything before. AI is low (≈ B), usually memory-bound `[sourced: Kim et al. 2025, §3.2 p.4]`.

An ARM does one prefill, then $L_g$ decode steps.

### 3.6 KV cache

In attention, each token produces a key (K) and a value (V) vector per layer. An ARM stores them so it does not recompute them at each step. This is valid because attention is **causal**: token $t$ only attends to earlier tokens, so their K and V never change. The KV cache avoids recomputation, but every decode step has to **read** the whole cache, and that traffic grows with $B \cdot L$ `[sourced: Kim et al. 2025, §2 p.2-3]`.

A DLM uses **bidirectional** attention: every position attends to every other. When a new token is revealed, the K and V of all other positions change. The standard KV cache therefore cannot be reused across DLM steps `[sourced: §2 p.2: "bidirectional attention is incompatible with standard KV caching"]`.

### 3.7 Naive DLM (no cache)

A naive DLM starts with $L = L_p + L_g$ masked positions. At each of the $K$ diffusion steps it runs a full forward pass over all $L$ positions. With $K = L_g$ (the convention the authors use, see §3.4 of the paper), that is one full-sequence pass per generated token. It is the worst case in the paper, and it is the "No Blocks" baseline in Figs. 1 and 3 `[sourced: §3.3 p.4; §3.4 p.5]`.

### 3.8 Block-wise DLM with KV cache

The sequence is split into blocks of $G$ tokens. Blocks are generated left to right, as in an ARM. Inside a block, all tokens are updated in parallel, as in a DLM. The paper: block-wise decoding "reuses the KV cache for the prompt and non-active blocks (ARM-like), while updating all tokens within the active block in parallel (DLM-like)", and "the diffusion steps K are typically distributed evenly across blocks" `[sourced: Kim et al. 2025, §2 p.2 and §3.4 p.5]`. "Non-active blocks" includes the blocks still to come, not only finished ones.

The paper calls this caching "approximate" but does not explain why. [hypothesis] The usual reason is that with bidirectional attention the cached K and V of the other blocks would change slightly whenever tokens in the active block change, and the cache ignores that change. The concrete scheme the paper uses is the "dual cache" variant of LLaDA from Fast-dLLM `[sourced: §3.1]`; the paper does not define it, so see the Fast-dLLM paper for its details.

**One block-wise decode, step by step (illustration; [hypothesis] where the paper does not spell it out).** Prompt of $L_p$ tokens, $L_g = 128$, $G = 32$, so 4 blocks, and $K = 128$ steps spread evenly, so 32 steps per block.

1. Run the prompt and all (still masked) blocks once; store their K and V.
2. Block 1 is active: for 32 steps, run a forward over the 32 active positions only, attending to the cached K/V of everything else, and reveal on average one token per step.
3. When block 1 is fully revealed, refresh the cache and move to block 2. Repeat until block 4 is done.

The paper's AI analysis omits the cost of initializing and refreshing this cache `[sourced: §3.2 p.4]`.

Each step processes only $G$ new tokens and attends to a cache of $L$ positions. So the per-step cost depends on $G$, not on $L_g$ `[sourced: §3.2 p.4; §3.4 p.5: "depending only on the block size G"]`.

### 3.9 Batch

Batch size $B$ is how many sequences are processed together. With batch $B$, the **weights are read once** per step and serve all $B$ sequences. That is why AI rises with $B$. The **KV cache is read separately for each sequence**, and its traffic also grows with $B$. At some point batching stops helping, and memory fills up (OOM) `[sourced: §3.5 p.6]`.

---

## 4. Asymptotic analysis (Table 1)

### 4.1 The table

Table 1, reproduced from page 3 of the PDF `[sourced: Kim et al. 2025, Table 1 p.3]`. It is written in $O(\cdot)$ notation, so it gives orders of magnitude, not constants.

| | ARM prefill | ARM decode | Block-wise DLM (KV cache) | Naive DLM (no KV cache) |
|---|---|---|---|---|
| **FLOPs** | $O(B\,L_p\,d^2) + O(B\,L_p^2\,d)$ | $O(B\,L_g\,d^2) + O(B\,L_g\,L_p\,d)$ | $O(K\,B\,G\,d^2) + O(K\,B\,G\,L\,d)$ | $O(K\,B\,L\,d^2) + O(K\,B\,L^2\,d)$ |
| **MOPs** | $O(d^2) + O(B\,L_p\,d)$ | $O(L_g\,d^2) + O(B\,L_g\,L_p\,d)$ | $O(K\,d^2) + O(K\,B\,L\,d)$ | $O(K\,d^2) + O(K\,B\,L\,d)$ |
| **AI** | $\approx O(B\,L_p)$ if $L_p \ll d$; $O(L_p)$ if $L_p \gg d$ | $\approx O(B)$ if $L_p \ll d$; $O(1)$ if $L_p \gg d$ | $\approx O(B\,G)$ if $L_p \ll d$; $O(G)$ if $L_p \gg d$ | $\approx O(B\,L)$ if $L_p \ll d$; $O(L)$ if $L_p \gg d$ |

Notation: $L = L_p + L_g$ (prompt plus generated); $B$ = batch; $d$ = hidden dimension; $K$ = number of diffusion steps; $G$ = block size; $N = L_g/G$ = number of blocks. The caption defines $N$, but $N$ does not appear in the table `[sourced: Table 1 p.3]`.

### 4.2 How to read each row

**FLOPs row.** Each cell has two terms. The $d^2$ term comes from the linear projections (Q, K, V, output, MLP): this is the "weight" cost. The term with $L$ or $L_p$ times $d$ comes from attention, where every query looks at every key. The attention term matters when the length is comparable to or larger than $d$ `[sourced: Table 1 caption p.3; reading]`.

- ARM prefill processes $L_p$ tokens once: FLOPs ∝ $B L_p d^2$.
- ARM decode takes $L_g$ single-token steps: FLOPs ∝ $B L_g d^2$. Each step sees only one new token.
- Block-wise DLM: $K$ steps, each over $G$ new tokens: FLOPs ∝ $K B G d^2$. The paper says the linear layers of each step are comparable to a prefill of length $G$, while the attention part is different, because it attends to a cache of $L$ positions `[sourced: §3.2 p.4]`.
- Naive DLM: $K$ steps, each over all $L$ positions: FLOPs ∝ $K B L d^2$, plus an attention term growing with $L^2$. It is the most expensive.

**MOPs row.** This is the key row. Each forward pass **reads all weights once**, so the $d^2$ term is paid **once per forward pass**. The DLM therefore pays $K \cdot d^2$ in weight traffic, once per diffusion step. The ARM decode pays $L_g \cdot d^2$, once per generated token. With $K = L_g$, the two weight costs are equal. The naive DLM also re-reads the KV of the whole sequence at every step: $K B L d$.

**AI row.** This is the ratio FLOPs/MOPs, simplified. The conditions $L_p \ll d$ and $L_p \gg d$ say which term dominates: the linear (weight) term or the attention term.

- ARM decode: AI ≈ $B$ when $L_p \ll d$. This confirms §3.2: at batch 1, AI ≈ 1. When $L_p \gg d$, AI drops to 1 **regardless of $B$**, because KV-cache traffic dominates.
- Block-wise DLM: AI ≈ $B\,G$. That is **$G$ times** the ARM decode AI at the same batch. The paper says block-wise decoding "exploits intra-block parallelism" `[sourced: §4 p.6]`.
- Naive DLM: AI ≈ $B\,L$. Very high, but because it does many redundant FLOPs.

**Derivation of the AI expressions (my calculation, not in the paper).** Dividing each row's FLOP term by its MOP term without approximating gives:

- ARM decode: AI = $B(d + L_p)/(d + B\,L_p)$.
- Block-wise DLM: AI = $B\,G\,(d + L)/(d + B\,L)$. At batch 1 this equals $G$ exactly.
- Naive DLM: AI = $B\,L\,(d + L)/(d + B\,L)$. At batch 1 this equals $L$ exactly.

[hypothesis: my calculation] These are the asymptotic expressions with the constants restored. The paper does not write them. They are useful for seeing where each order of magnitude comes from, and they are the basis for the consistency checks in §10.

**Summary of the table (paper, §3.2 p.3-4).** A block-wise DLM with KV cache has higher AI than an ARM decode at the same batch, by a factor of $G$. The naive DLM has the highest AI, and also the highest cost. An ARM decode at small batch is memory-bound. The figures below follow from this.

**Regime caveat [hypothesis].** The DLM rows state their regime conditions in terms of $L_p$. The expressions above show that for those rows the regime depends on the total $L$. This is probably a simplification in the paper; I have not verified it.

---

## 5. Results, section by section

### 5.1 §3.3: runtime of ARM and naive DLM (Figure 1)

![Figure 1: runtime of ARM and naive DLM as a function of generation length Lg, for a short (128) and a long (2k) prompt](figures/fig1-naive-dlm-vs-arm-runtime.png)

*Figure 1 from Kim et al. 2025, arXiv 2510.04146, CC BY 4.0. Cropped from the PDF, content unchanged.*

**What it shows.** Runtime in milliseconds (y-axis) against generation length $L_g$ (x-axis: 32, 64, 128, 256, 512, 1k). Panel (a): prompt of 128 tokens. Panel (b): prompt of 2k. The black line is the **naive DLM** (LLaDA, no cache, $K = L_g$, batch 1). The bars are the **ARM** (LLaMA-3-8B), with its prefill (light blue, small) and decode (red) parts `[sourced: Kim et al. 2025, Fig. 1 and §3.3 p.4]`.

**Printed values.**

| $L_g$ | 32 | 64 | 128 | 256 | 512 | 1k |
|---|---|---|---|---|---|---|
| (a) naive DLM, prompt 128 (ms) | 1500 | 4000 | 10000 | 26000 | 84000 | 254000 |
| (a) ARM bar, prompt 128 (ms) | no label | no label | 3700 | 7500 | 15000 | 30000 |
| (b) naive DLM, prompt 2k (ms) | 14000 | 29000 | 60000 | 126000 | 277000 | 685000 |
| (b) ARM bar, prompt 2k (ms) | no label | no label | 4300 | 8300 | 16000 | 32000 |

These are the labels printed on the figure `[sourced: Kim et al. 2025, Fig. 1, printed labels]`.

**What it shows and why.**

- The naive DLM grows faster than linearly with $L_g$. With $K = L_g$, every new token adds a step, and each step runs over the whole sequence. This is the $K \cdot L$ cost in Table 1.
- The ARM grows roughly linearly with $L_g$ through decode.
- With a 2k prompt the naive DLM is already slower at $L_g = 32$ (14000 ms). The text says "DLM latency is higher even at small $L_g$" `[sourced: §3.3 p.5]`.
- With a 128 prompt the naive DLM is fast for small $L_g$ ("quite fast"). At $L_g = 128$ it costs 10000 ms, against 3700 ms for the ARM bar.
- The ARM bars for prompt 128 and 2k are similar (3700 vs. 4300 ms at $L_g = 128$). In this setup the prompt length adds little to decode time `[hypothesis: the paper does not separate this effect]`.

**Conditions.** Batch 1, FP16, no approximate cache, $K = L_g$. The paper does not say whether Fig. 1 is measured or modeled. It says the work combines "profiling data" with "roofline modeling analysis" `[sourced: §1 p.2]`. Only Fig. 2 is explicitly labeled "simulated".

### 5.2 §3.3: roofline placement (Figure 2)

![Figure 2: roofline placement of ARM prefill, ARM decode and naive DLM on an A6000](figures/fig2-roofline-a6000.png)

*Figure 2 from Kim et al. 2025, arXiv 2510.04146, CC BY 4.0. Cropped from the PDF, content unchanged.*

**What it shows.** A log-log plot. The x-axis is AI (FLOP/byte, from 1 to 10⁴). The y-axis is performance (GFLOP/s). The black sloped line is the A6000 memory ceiling. The grey horizontal line is peak compute (154.8 TFLOP/s). The bend is the ridge (201.6 FLOP/byte) `[sourced: Kim et al. 2025, Fig. 2 and App. A]`.

**Points.**

The roofline models LLaMA-3 with a 2k-token sequence length `[sourced: §3.3 p.4]`.

- **LLaMA decode** (blue square): AI ≈ 1, on the sloped ceiling. [hypothesis] This matches the batch-1 decode of §3.2; the paper does not restate the batch for Fig. 2 `[sourced: §3.3 p.4: "ARM decode... sits on the bandwidth roof and is memory-bound"]`.
- **LLaMA prefill** (red circle): AI on the order of 10³ (approximate reading: about 700), on the flat ceiling. Compute-bound.
- **LLaDA** (green crosses, labeled Seq32, Seq128, Seq1k, Seq32k): these go from the sloped region up to the flat ceiling. Approximate positions read from the plot: Seq32 ≈ 140, Seq128 ≈ 210 (on the ridge), Seq1k ≈ 540, Seq32k ≈ 2200 FLOP/byte `[sourced: Kim et al. 2025, Fig. 2, approximate reading]`.

**What the text says.** "Short sequences (e.g., up to 128 tokens) lie near the bandwidth roof, while longer sequences cross the ridge point and become compute-bound" `[sourced: §3.3 p.5]`.

**Caveats.**

- **It is a simulation, not a measurement.** The caption says "simulated for an NVIDIA RTX A6000".
- Table 1 is asymptotic, and the ridge and points are computed with constants that the paper does not state. Read Fig. 2 as a qualitative picture.

### 5.3 §3.4: block-wise DLM with KV cache (Figure 3, Table 2)

![Figure 3: runtime and AI of naive DLM and block-wise DLM with KV cache](figures/fig3-block-wise-runtime-and-ai.png)

*Figure 3 from Kim et al. 2025, arXiv 2510.04146, CC BY 4.0. Cropped from the PDF, content unchanged.*

**Conditions.** Prompt $L_p = 1k$. Block sizes $G \in \{32, 64, 128\}$. $K = L_g$ `[sourced: §3.4 p.5]`. The batch is not restated in §3.4; §3.3 uses B=1, so Fig. 3 is most likely batch 1 [hypothesis]. The hardware default is the A6000 (§3.1); the figure does not restate it.

**Panel (a): runtime (ms) against $L_g$.** Colored lines are block-wise DLM with $G = 32$ (blue), $64$ (orange) and $128$ (green). The black line is the naive DLM ("No Blocks"). Red and light-blue bars are the ARM for reference `[sourced: Fig. 3 caption]`.

Printed labels:

| $L_g$ | 128 | 256 | 512 | 1k | 2k |
|---|---|---|---|---|---|
| Naive DLM (ms) | 14000 | 35000 | 76000 | 207000 | 609000 |
| Block-wise, $G = 32$ (ms) | no label | 15000 | 32000 | 74000 | 186000 |
| ARM red bar (ms) | no label | no label (the 15000 label at 256 sits on the block-wise lines) | 15000 | 30000 | 63000 |

The ratios between labels I can read (naive / block-wise $G=32$) are 2.3× at 256, 2.4× at 512, 2.8× at 1k and 3.3× at 2k `[sourced: Fig. 3a labels; my calculation]`. The text says "roughly 2× to 3×" `[sourced: §3.4 p.5]`. The upper end of the plot is slightly above 3×.

**Panel (b): aggregate AI against $L_g$.** Grouped bars with printed values:

| $L_g$ | 128 | 256 | 512 | 1k | 2k |
|---|---|---|---|---|---|
| No blocks | 560 | 590 | 642 | 725 | 844 |
| Block 32 | 38 | 35 | 33 | 32 | 32 |
| Block 64 | 67 | 64 | 62 | 61 | 61 |
| Block 128 | 120 | 117 | 116 | 115 | 115 |

`[sourced: Kim et al. 2025, Fig. 3b, printed labels]`

**What it shows and why.**

- With blocks, runtime drops by a factor of about 2 to 3 compared with the naive DLM. The paper attributes this to the KV cache avoiding recomputation of the prefix and finished blocks, and to each step attending only to $G$ new tokens `[sourced: §3.4 p.5]`.
- **AI drops with blocks** (from 560-844 to 32-120) and **does not depend on $L_g$**: it stays at about $G$. The paper says "this approach not only reduces the AI but also makes it invariant to the generation length, depending only on the block size G" `[sourced: §3.4 p.5]`.
- **Lower AI means lower latency here.** The naive DLM is compute-bound, and its FLOPs are redundant, so removing FLOPs lowers time. The paper says: "This reduction in AI translates into lower latency in compute-bound settings" `[sourced: §3.4 p.5]`. This runs against the intuition "more AI, more speed": the naive DLM has the highest AI in the figure and the highest runtime.
- **Even with the cache, the DLM is still slower than the ARM when $K = L_g$.** The paper: "even with KV caching, the DLM remains slower than the ARM at matched prompt and output lengths when K scales with Lg", because $K = L_g$ "implies that the model denoises and finalizes only one token per step on average, which is hugely inefficient" `[sourced: §3.4 p.5]`. In the labels above, block-wise $G=32$ takes 32000 vs. 15000 ms (512), 74000 vs. 30000 (1k) and 186000 vs. 63000 (2k), about 2 to 3× the ARM `[sourced: Fig. 3a labels; my calculation]`. **This is the most important point of Fig. 3 for our project:** the cache alone does not make a DLM fast; fewer steps (more tokens per step) are needed.
- The paper does not define "aggregate AI". [hypothesis] It is most likely total FLOPs over total bytes for the whole generation.

**Table 2 (Appendix B): quality with and without blocks.** Reproduced in full in §6 below.

### 5.4 §3.5: throughput against batch size (Figure 4)

![Figure 4: throughput as a function of batch size for ARM and block-wise DLM](figures/fig4-throughput-vs-batch-size.png)

*Figure 4 from Kim et al. 2025, arXiv 2510.04146, CC BY 4.0. Cropped from the PDF, content unchanged.*

**Conditions.** A100 80 GB (§3.5). $L_g = 128$. Block size $G = 32$, $K = L_g$ for the DLM. Prompt 128 (a) or 2k (b). The naive DLM is not shown; the paper cites prior work saying it does not benefit from batching `[sourced: §3.5 p.6]`.

**What it shows.** Throughput in tokens/s (y-axis) against batch $B$ (x-axis). Blue line: LLaMA-3 (ARM). Orange line: block-wise DLM (LLaDA with dual cache). The paper does not define throughput; [hypothesis] I read it as generated tokens per second of total wall-clock time.

**Approximate values read off the plot (not printed).** `[sourced: Kim et al. 2025, Fig. 4, approximate reading]`

| Batch | 1 | 4 | 8 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|
| (a) ARM, prompt 128 (tok/s) | ~25 | ~115 | ~230 | ~440 | ~520 | ~575 |
| (a) block DLM, prompt 128 (tok/s) | ~25 | ~75 | ~110 | ~125 | ~133 | ~130 |
| (b) ARM, prompt 2k (tok/s) | ~25 | ~97 | ~125 | ~150 | ~160 (OOM beyond) | — |
| (b) block DLM, prompt 2k (tok/s) | ~25 | ~37 | ~42 (OOM beyond) | — | — | — |

**What it shows and why.**

- **At batch 1 both curves start at about the same point** (about 25 tok/s).
- **The ARM scales with almost no plateau up to batch 16-24.** At batch 1 the ARM is memory-bound: each extra sequence reuses weights that have already been read, and cost per token falls. The paper: "the ARM's lightweight, memory-bound decoding effectively leverages batch parallelism" `[sourced: §3.5 p.6]`.
- **The DLM flattens around batch 8-16** at about 120-130 tok/s in panel (a). The text says "plateaus around 8" `[sourced: §3.5 p.6]`. On the plot the plateau starts between 8 and 16 `[approximate reading]`.
- **Why the DLM plateaus earlier.** Each block already has $G$ parallel tokens, so each step is denser in compute. Each sequence also pays $K$ refinement steps. The paper: "its compute-heavy block generation leads to an earlier performance plateau, and the high cumulative cost of iterative refinement results in a lower overall peak" `[sourced: §3.5 p.6]`.
- **OOM.** In panel (b) the block-wise DLM hits out-of-memory before the ARM does. The paper explains that attention inside a block is bidirectional, so the KV cache for the full $L = L_p + L_g$ must stay resident. Peak memory therefore grows as $B \cdot L$ `[sourced: §3.5 p.6]`.
- **Prompt length.** With a 2k prompt both curves flatten sooner and lower. The paper: the KV cache read "becomes the dominant part of the workload, limiting the potential throughput gains from batching" `[sourced: §3.5 p.6]`.

**Explicit claim.** "ARMs consistently exhibit better batching scalability than DLMs across all prompt lengths" `[sourced: §3.5 p.6]`. Based on the figure values, this holds for prompt lengths 128 and 2k.

### 5.5 Appendix A: roofline parameters

- Peak dense FP16, A6000: 84 SM × 4 Tensor Cores/SM × 128 FMA/(cycle·Tensor Core) × 1.8 GHz × 2 FLOP/FMA = **154.8 TFLOP/s**.
- Memory bandwidth: **768 GB/s**.
- Ridge: 154.8 TFLOP/s / 768 GB/s = **201.6 FLOP/byte**.
- Source of the specifications: NVIDIA GA102 architecture whitepaper `[sourced: App. A p.10]`.

The paper gives no ridge for the A100. We do not compute one.

---

## 6. Appendix B: impact of block-wise decoding on generation quality

### 6.1 What the appendix is for

§3.4 claims that block-wise decoding with KV cache is faster and "preserves (and can even improve) task accuracy". Appendix B tests the accuracy claim `[sourced: §3.4 p.5]`. The speed side is in §5.3 of this note.

### 6.2 Setup

- Benchmarks: GSM8K (math, 4-shot, exact match) and HumanEval (code, 0-shot, pass@1), following the protocol of Fast-dLLM `[sourced: App. B p.10]`.
- Generation length $L_g = 128$ for every row.
- Block sizes $G \in \{64, 32, 16, 8\}$, plus a "None" row with no blocks (the naive DLM).
- Model: LLaDA-8B-Instruct (the paper does not restate the model in this appendix).

### 6.3 Table 2, reproduced

Table 2 `[sourced: Kim et al. 2025, Table 2 p.10]`:

| Block size $G$ | GSM8K (4-shot, EM) | HumanEval (0-shot, pass@1) |
|---|---|---|
| None (naive) | 63.2 | 13.4 |
| 64 | 73.8 | 34.1 |
| 32 | 73.6 | 35.4 |
| 16 | 75.7 | 38.4 |
| 8 | 75.0 | 38.4 |

### 6.4 Results with exact numbers

- **GSM8K:** naive 63.2. Any block size is higher: 73.8 (G=64), 73.6 (G=32), 75.7 (G=16), 75.0 (G=8). The gain is between +10.4 and +12.5 points. The best row is G=16 (75.7).
- **HumanEval:** naive 13.4. Block sizes give 34.1 (G=64), 35.4 (G=32), 38.4 (G=16), 38.4 (G=8). The gain is between +20.7 and +25.0 points. G=16 and G=8 tie.
- The paper: "block-wise decoding consistently improves accuracy across both math and coding tasks compared to the naive DLM baseline" `[sourced: App. B p.10]`.
- The paper also says "while the block size G is a hyperparameter whose optimal value may vary across tasks, all block-wise configurations outperform the naive DLM in our experiments" `[sourced: App. B p.10]`.

### 6.5 Why the results come out this way (the paper's explanation)

The paper offers two explanations. Both are stated as likely, not tested:

1. **End-of-text (EOT) overfilling.** In a naive DLM "generation can collapse because the model can 'cheat' by repeatedly filling |EOT| from later positions, since this is easy, leading to degenerate outputs." Blocks force parallel generation inside the active block and so limit this shortcut `[sourced: App. B p.10]`.
2. **Weak left-to-right inductive bias at block level.** Blocks impose an ordering between blocks, which the paper says can help reasoning-type tasks where left-to-right structure matches step-by-step reasoning `[sourced: App. B p.10]`.

[hypothesis] Neither explanation is isolated by an experiment in the paper. An ablation that fixes EOT handling would separate them. The block rows also use the approximate (dual) cache, so part of the difference could come from the cache approximation itself; the paper does not separate block structure from caching. The unmasking rule used in the "None" row is not stated either.

### 6.6 Figures and tables in Appendix B

Appendix B has no figure; its only data is Table 2 above.

### 6.7 Limitations of Appendix B

- **One run per cell.** No repetitions, variance, or confidence intervals are reported. The text does not mention any `[sourced: search of the full text]`.
- **The K for the "None" row is not stated.** Given §3.3, it is probably $K = L_g$, but the paper does not say so `[hypothesis]`.
- **Two benchmarks only, both in English.** Math and code, no open-ended generation.
- **The block size effect is not monotone** (G=16 is best for GSM8K, G=8 ties G=16 on HumanEval). The gap between G=16 and G=8 is small, with no error bars, so it is not reliable.
- **Consistency check.** The G=32 row (73.6, 35.4) is the same as the K=128 row of Table 3 `[hypothesis: my cross-check; the two tables use the same setting, $L_g = 128$, $G = 32$]`.

### 6.8 What this means for our project [hypothesis]

- Block size is one of the knobs our planners depend on through the grouping rule and the block schedule. The paper shows that block size alone moves GSM8K by about 12 points at fixed $L_g$. Any Stage 2 comparison should fix and report $G$ for every planner, and ideally sweep it.
- The paper's EOT explanation predicts that our naive or unblocked settings can collapse on long outputs. The h001 smoke run (below) shows a related degradation with fewer steps, not with blocks, so the two effects should be kept apart.
- The paper compares on English reasoning and code. Our Spanish outputs may behave differently; the EOT mechanism is about the end-of-text token, not about language, so it may transfer, but that is a hypothesis.

---

## 7. Appendix C: implications of reducing the number of sampling steps

### 7.1 Why the appendix exists

§4 says reducing the number of sampling steps K is the "most critical path" to making open DLMs competitive. Appendix C measures how far throughput moves when K is reduced, and what it costs in quality `[sourced: §4 p.6-7; App. C p.10-11]`.

### 7.2 Setup

- LLaDA (block-wise, dual cache), block size $G = 32$, generation length $L_g = 128$.
- Baseline $K = 128$ (where $K = L_g$). Reduced to $K \in \{64, 32, 16, 4\}$.
- Prompts of 128, 512 and 2048 tokens for the throughput sweep (Figure 5).
- K is reduced **mechanically**: the number of tokens revealed per step rises, without a confidence-based rule. For $K = 4$, each 32-token block is denoised in one step `[sourced: App. C p.10-11]`.
- Hardware: the paper does not state the GPU for Fig. 5 `[sourced: App. C p.10-11]`. Section 3.5 says its experiments run on A100, but Fig. 5 is not part of §3.5. [hypothesis] The ARM and K=128 curves at prompt 128 look like those of Fig. 4a, so Fig. 5 is probably the same A100 setup.
- The paper notes the "memory footprint remaining unchanged since only the number of iterations is reduced" `[sourced: App. C p.11]`: fewer steps do not move the OOM points.

### 7.3 Figure 5

![Figure 5: throughput as a function of batch size for ARM and block-wise DLM with varying numbers of sampling steps K](figures/fig5-throughput-fewer-steps.png)

*Figure 5 from Kim et al. 2025, arXiv 2510.04146, CC BY 4.0. Cropped from the PDF, content unchanged.*

**What it shows.** Three panels: prompt 128 (left, with the throughput-gain arrow), prompt 512 (top right) and prompt 2048 (bottom right). Each shows throughput (tokens/s) against batch size, for the ARM (blue) and for LLaDA at K = 128, 64, 32, 16 and 4. "OOM" marks the point where memory runs out.

**Approximate values, prompt 128 (read off the plot, not printed).** `[sourced: Kim et al. 2025, Fig. 5, approximate reading]`

| Curve | Batch 1 (tok/s) | Plateau, batch ~12-24 (tok/s) |
|---|---|---|
| LLaDA K=128 | ~25 | ~130 |
| LLaDA K=64 | ~45 | ~245 |
| LLaDA K=32 | ~95 | ~435 |
| LLaDA K=16 | ~190 | ~720 |
| LLaDA K=4 | ~820 | ~1400 |
| LLaMA-3 (ARM) | ~25 | ~575 (at batch 32) |

**What I read from the plot (approximate).**

- **At batch 1, the gain is nearly proportional to the reduction in steps.** K=4 gives about 33× the K=128 throughput, against 32× fewer steps. K=16 gives about 7.6×, against 8× fewer steps. [hypothesis: approximate reading]
- **On the plateau, the gain is less than proportional, and it shrinks as K gets small.** From the readings above: K=128→64 (2× fewer steps) gives ≈1.9×; 64→32 (2×) ≈1.8×; 32→16 (2×) ≈1.65×; 16→4 (4×) only ≈1.9×. Overall, K=128→4 (32× fewer steps) gives ≈10×. The text says "the peak throughput scales nearly proportionally as K decreases" `[sourced: App. C p.11]`; that holds roughly down to K=32 (4× fewer steps, ≈3.3×) and clearly not below `[hypothesis: approximate reading]`.
- **At batch 1, a modest step cut already beats the ARM.** Prompt 128, batch 1: ARM ≈25-28 tok/s, K=64 ≈45-50 tok/s, K=32 ≈95-100 tok/s `[sourced: Fig. 5, approximate reading]`. The quality cost at those K (Table 3, below) is −3.0 GSM8K / −3.1 HumanEval at K=64 and −11.9 / −17.7 at K=32 `[sourced: Table 3]`. So halving the steps roughly doubles batch-1 speed past the ARM at a small quality cost; going further costs much more quality.
- **Longer prompts (other panels; approximate readings by the second reviewer, not re-checked).** At prompt 512, K=16 and K=4 stay above the ARM at every batch. At prompt 2048, even K=4 (≈160 tok/s) only matches the ARM plateau and hits OOM around batch 8: cutting steps does not fix the long-context memory limit `[sourced: Fig. 5, approximate reading]`.
- **At batch 16-24, K=16 is above the ARM** (about 720 vs. about 480-520 tok/s). This is the paper's point: "reducing the number of sampling steps... has the potential to enable DLMs to surpass ARMs in throughput" `[sourced: App. C p.11]`.

### 7.4 Table 3, reproduced

Table 3 `[sourced: Kim et al. 2025, Table 3 p.11]`:

| Sampling steps K | GSM8K (4-shot, EM) | HumanEval (0-shot, pass@1) |
|---|---|---|
| 128 | 73.6 | 35.4 |
| 64 | 70.6 | 32.3 |
| 32 | 61.7 | 17.7 |
| 16 | 29.7 | 9.1 |
| 4 | 6.1 | 3.7 |

### 7.5 Results with exact numbers

- Going from K=128 to K=64 costs 3.0 GSM8K points (73.6 → 70.6) and 3.1 HumanEval points (35.4 → 32.3).
- K=32 costs 11.9 GSM8K points (→ 61.7) and 17.7 HumanEval points (→ 17.7 from 35.4).
- K=16 drops GSM8K to 29.7 (−43.9) and HumanEval to 9.1 (−26.3).
- K=4 drops GSM8K to 6.1 (−67.5) and HumanEval to 3.7 (−31.7).
- The paper: "naively reducing the number of steps results in severe accuracy drops, underscoring the necessity of advanced methods such as confidence-based multi-token finalization, autoregressive guidance, or distillation" `[sourced: App. C p.11]`.

### 7.6 Why the results come out this way

- **At batch 1, the cost per diffusion step is roughly constant, so throughput scales with 1/K.** If each forward pass takes about the same time at batch 1, fewer forward passes means proportionally more tokens per second. This is consistent with Figure 5's batch-1 curves. [hypothesis: the paper does not state the per-step cost]
- **At larger batch, the compute saturates, so the gain flattens.** Fewer steps leave per-step cost unchanged, and the plateau is set by the total compute and memory traffic. [hypothesis]
- **Quality collapses because a mechanical reduction forces many tokens per step with no rule for which ones to commit.** [hypothesis: the paper shows the drop, not the mechanism] Table 3 shows the cost. The paper's remedy list (confidence-based multi-token finalization, AR guidance, distillation) is the family of methods our planners belong to.

### 7.7 Limitations of Appendix C

- **Mechanical reduction only.** The paper does not use a confidence rule here. [hypothesis] A rule-based reduction would likely lose less quality, but that is not guaranteed and the paper does not measure one.
- **One run per cell** and no variance reported.
- **Hardware for Fig. 5 is not stated.**
- **Table 3 uses only GSM8K and HumanEval, both English.**
- **Throughput is not defined** in the paper. It is unclear whether prefill is included, and the approximate readings may hide this.
- **Approximate readings** from the plot are not printed values.

### 7.8 What this means for our project [hypothesis]

This is the closest thing in the paper to our planners.

- **Count rules are how we lower K.** The `threshold` and `factor` count rules (see [count-rule](../../../vault/10-research/concepts/count-rule.md)) choose how many tokens to reveal per step, based on confidence. Appendix C says a mechanical reduction costs a lot of quality. The question for Stage 2 is whether an adaptive rule keeps quality at a given NFE, which is what the paper says the field needs.
- **Compare at matched quality, not matched K.** Table 3 shows quality against K. The equivalent for us is quality against NFE, for each planner, at matched NFE.
- **The h001 smoke run shows the same direction, with our metric.** In [measured: [2026-10-26-h001-smoke](../../../vault/30-experiments/2026-10-26-h001-smoke.md)], Qwen3-0.6B with a fixed step schedule had its broken-word (OOV) token rate go from 4.8% at 256 steps (reference) to 29.8% at 128 steps and 50.2% at 64 steps. That is 10 Spanish prompts, one seed, a draft dataset, and an unvalidated metric, so it is a smoke result, not evidence. The direction matches the paper's quality drop with fewer steps, but the paper measures GSM8K and HumanEval, not broken words. [hypothesis: the link between the paper's K-reduction result and our broken-word rate is our inference]
- **Batch 1 is where step count should translate into speed.** If Stage 2 measures only batch 1, the NFE gain should show up as wall-clock gain on this reading. Whether it does is a measurement we have not made.

---

## 8. Conclusions and limitations

### 8.1 The paper's conclusions

From §4 and the appendices `[sourced: Kim et al. 2025, §4 p.6-7]`:

1. The naive DLM has a latency overhead that grows with context length.
2. A block-wise DLM with approximate KV cache is "an indispensable strategy" for scaling with context.
3. In batched serving, ARMs give more throughput because their memory-bound decode uses the batch well and the DLM saturates earlier.
4. The two bottlenecks of open DLMs are poor scaling with context and high cost of iterative refinement. To approach ARM speed, the number of steps K must come down.
5. Closed DLMs (Gemini Diffusion, Mercury) report large latency gains (the introduction cites claims of up to 10× faster) `[sourced: §1 p.2, §4 p.6]`. [hypothesis] Since they are closed, these claims cannot be checked with the paper's open-model setup.
6. Orthogonal optimizations (low precision, sparse attention) may give more speedup. The paper does not evaluate them `[sourced: §4 p.7]`.

### 8.2 Limitations and setup facts

The paper has no limitations section. **Stated by the paper as limits of its analysis:** the cache initialization and refresh cost is omitted from the AI analysis; $K = L_g$ is "hugely inefficient"; orthogonal optimizations (low precision, sparse attention) are not evaluated `[sourced: §3.2 p.4, §3.4 p.5, §4 p.7]`. **The rest of this list are setup facts that limit how far the results generalize** (our reading):

- One GPU type per section (A6000 and A100), FP16, PyTorch/CUDA `[sourced: §3.1]`.
- The roofline is simulated (Fig. 2) and the AI analysis is asymptotic (Table 1) `[sourced: Fig. 2 caption; §3.2]`.
- Original LLaDA has no KV cache; the authors use the Fast-dLLM dual-cache variant `[sourced: §3.1]`.
- The AI analysis omits the cost of initializing and periodically refreshing the cache: "The cost of initializing and periodically updating this cache via a full-attention pass is omitted" `[sourced: §3.2 p.4]`.
- Quality is measured only on GSM8K and HumanEval, in English `[sourced: App. B, App. C]`.
- Step reduction is mechanical, without the advanced methods the authors cite `[sourced: App. C p.11]`.
- The convention $K = L_g$ implies "the model denoises and finalizes only one token per step on average", which the authors call inefficient `[sourced: §3.4 p.5]`.

### 8.3 Limitations we see [hypothesis]

- **No repetitions or variance.** No number in the text comes with repetitions, standard deviation, or confidence intervals. A search of the extracted text found no mention of variance or repeats `[sourced: search of the full text]`.
- **Implementation.** Both models run in PyTorch reference code. There is no vLLM, optimized kernels, or continuous batching. Absolute numbers, and the ARM/DLM gap, may depend on that implementation.
- **One model pair at 8B.** At smaller scale (for example Qwen3-0.6B on our laptop), the balance between weights, attention and per-step overhead differs.
- **Uniform K per block.** Table 1 assumes steps are spread evenly across blocks `[sourced: §3.4 p.5]`. Adaptive count rules give a different number of steps per block and per sequence, and the table does not model that.
- **Fixed-length batches.** All sequences have $L_g = 128$. With adaptive early stopping, a batch waits for its slowest sequence, which the paper does not model. This is also the batch-wait point in issue #12.
- **Sampling overhead.** The paper does not analyze the cost of the sampling step (softmax and ranking over the vocabulary at each step). With K steps, that cost adds up.
- **Throughput definition.** Not stated; it is unclear whether prefill is included.
- **No A100 roofline.** Figs. 4 and 5 use the A100, but the roofline analysis is for the A6000. The two cannot be compared directly without the A100 ridge.

---

## 9. Implications for our project [hypothesis]

Everything in this section is our interpretation. Measured values are marked.

**What we have measured.** Qwen3-0.6B autoregressive decoding on an RTX 4050 laptop GPU, bf16, HF eager, 10 prompts, 256 tokens, 3 repeats `[measured: [2026-10-28-ar-laptop-smoke](../../../vault/30-experiments/2026-10-28-ar-laptop-smoke.md)]`:

| Batch | tok/s | p50 latency (s) |
|---|---|---|
| 1 | 20.9 | 9.514 |
| 2 | 42.9 | 9.098 |
| 4 | 77.0 | 9.636 |
| 8 | 143.2 | 10.448 |

Throughput at batch 8 over batch 1: ×6.9 `[measured]`.

Caveats from the laptop note: a single run per batch size; batch 8 over 10 prompts is a partial batch (it duplicates prompts to fill the batch), whose effect is unmeasured; power, thermal state and GPU exclusivity were not controlled.

**Comparison with the paper, with caution.** Kim et al. (LLaMA-3-8B, A100, prompt 128, $L_g = 128$) show, read approximately from Fig. 4a, about 25-28 tok/s at batch 1 and about 230 at batch 8, or about ×8-9 `[sourced: Fig. 4a, approximate reading]`. [hypothesis] With four points of ours against approximate readings, the most we can say is that both rise strongly with batch. The absolute numbers are not comparable: different model size (0.6B vs. 8B), GPU, engine, and generated length (256 vs. 128). [hypothesis: only the shape is comparable]

Our batch-1 number is about 1000/20.9 ≈ 48 ms per token, for a model roughly 13 times smaller. This fits the overhead hypothesis in the laptop note: at batch 1, per-token Python overhead may be the bottleneck, not memory `[hypothesis: not profiled; see [2026-10-28-ar-laptop-smoke](../../../vault/30-experiments/2026-10-28-ar-laptop-smoke.md)]`.

**Implications.**

1. **At batch 1, DLM cost is forward passes times cost per forward.** If per-forward cost is roughly constant at batch 1 (as Fig. 5 suggests for block-wise LLaDA with cache, prompt 128), lowering NFE with count rules should lower wall-clock time roughly in proportion. This needs measuring. It connects directly to [nfe](../../../vault/10-research/concepts/nfe.md) and to the Stage 2 metric.
2. **K = L_g is the worst case, not the typical planner.** A `threshold` or `factor` planner reveals several tokens per step, so its NFE is below $L_g$. The paper names this as the main lever `[sourced: §4 p.6-7]`. The informative Stage 2 contrast is adaptive NFE against fixed K, at matched quality.
3. **Quality is a curve.** Table 3 shows that reducing K without a rule drops GSM8K from 73.6 to 6.1. A planner that lowers NFE but loses quality is not useful. This matches the "curve, not a point" protocol in issue #12.
4. **Report the cache configuration.** The naive DLM is 2 to 3 times slower than the block-wise DLM with KV cache (Fig. 3a) at the same K, so the same NFE, and it has higher AI. So neither AI nor NFE alone predicts speed: NFE is comparable only at a fixed cache and block configuration, and wall-clock must be measured too (this matches the AGENTS.md rule to report wall-clock when a KV cache is used). [hypothesis]
5. **Batch.** If Stage 2 measures only batch 1, the paper says the comparison can change at large batch, where the ARM has more throughput (Fig. 4). A planner with variable steps per sequence may also lose part of its advantage in batch, because the batch waits for the slowest sequence. Issue #12 already states this as the author's own hypothesis (the last bullet of its "what it implies" section).
6. **Memory.** LLaDA-8B has 8.02 billion parameters in BF16 (per the vault note [llada-8b](../../../vault/10-research/models/llada-8b.md)), roughly 16 GB of weights. That does not fit in a 6 GiB laptop GPU, but does fit a 24 GB shared RTX 4090. With blocks and long prompts, OOM (Fig. 4b) arrives sooner. [hypothesis: my calculation from the vault note]
7. **Spanish.** The paper uses English. Token count for the same text varies by language (fertility, see [fertility](../../../vault/10-research/concepts/fertility.md)), so the cost per word may differ. The paper does not measure this `[hypothesis]`.

**Cheap checks we could run [hypothesis].**

- Measure forward passes and wall-clock time of a `threshold` planner against fixed K, at batch 1, on the 4090, on the same prompts.
- Repeat a K sweep as in Fig. 5, on Spanish, with LLaDA or Dream, and check whether the gain per halving holds.
- Profile batch 1 against batch 8 to test the memory-bound reading. The laptop note already lists this as pending.

---

## 10. Discrepancies and open questions

The following do not close, and none has been resolved. Each is a question to check against the paper's code, not a finding.

1. **Fig. 2 and Table 1.** I could not reconcile the positions of the LLaDA points in Fig. 2 with the Table 1 expressions. The paper does not give the constants used in the simulation.
2. **Fig. 3b, naive DLM AI.** I could not reconcile the naive-DLM aggregate AI (560-844) with the Table 1 expression at batch 1. The block-wise values do match $G$ at batch 1. The paper does not define "aggregate AI".
3. **Ridge batch for block DLM.** The simple form AI ≈ $B\,G$ suggests block-wise DLM with G=32 approaches the A6000 ridge near batch 6. That form assumes $B\,L \ll d$. For $L$ of 1k-2k the exact expression saturates below the ridge, but this depends on $d$, which the paper does not report. I do not state a batch at which the ridge is reached.
4. **"Nearly proportional" in Appendix C.** True per halving; not for the full 32× range (about 10× throughput). Based on approximate readings.
5. **Plateau "around 8" in §3.5.** The plot suggests the plateau begins between 8 and 16 for prompt 128. Approximate reading.
6. **Regime conditions in Table 1.** Written with $L_p$; the expressions above depend on $L$.
7. **Table 1 caption.** Defines $N = L_g/G$, which does not appear in the table.
8. **Hardware for Fig. 3 and Fig. 5.** Fig. 3 uses the default A6000 (not stated in the figure); Fig. 5 states none.
9. **K for the "None" row in Table 2.** Not stated.
10. **The "10×" claim in the introduction.** The PDF writes the multiplier with a glyph the text extractor does not decode; read visually as "10×" `[sourced: §1 p.2, visual reading]`.

**Open questions for the team.**

- Do we report Stage 2 at batch 1 only, or also at the largest batch that fits, as the paper does?
- How do we count NFE in a batch when each sequence stops at a different step: the batch maximum or the mean? [hypothesis]
- Which cache configuration do we use for DLMs in the speed comparison: none, prefix cache, or dual cache? It changes the result (Fig. 3). [hypothesis]
- Do we need a profiler (Nsight or `torch.profiler`) to check the batch-1 memory-bound reading for our models? [hypothesis]

---

## 11. Glossary

| Term | Short definition |
|---|---|
| FLOP | One floating-point operation (add or multiply). |
| Bytes moved (MOP) | Bytes read or written to GPU memory. |
| AI (arithmetic intensity) | FLOPs divided by bytes moved. |
| Roofline | Log-log plot of attainable performance against AI, with memory and compute ceilings. |
| Ridge point | The AI where the two ceilings meet: peak compute / bandwidth. |
| Memory-bound | Limited by bandwidth: AI below the ridge. |
| Compute-bound | Limited by peak compute: AI above the ridge. |
| Prefill | Processes the whole prompt in one pass (matrix-matrix). |
| Decode | Produces one token per pass (matrix-vector). |
| KV cache | Stores K and V of earlier tokens so they are not recomputed. |
| Naive DLM | DLM without cache; recomputes the whole sequence each step. |
| Block-wise DLM | DLM that generates blocks of $G$ tokens left to right, with approximate KV cache. |
| Dual cache | Fast-dLLM variant that caches prefix and block suffix. |
| Batch $B$ | Number of sequences processed together. |
| Throughput | Generated tokens per second. The paper does not say whether prefill is included. |
| OOM | Out of memory. |
| $L_p$, $L_g$, $L$ | Prompt length, generated length, and total ($L_p + L_g$). |
| $d$ | Hidden dimension. Not reported by the paper. |
| $K$ | Number of diffusion steps. |
| $G$ | Block size. |
| NFE | Number of forward passes. See [nfe](../../../vault/10-research/concepts/nfe.md). |
| GEMM / GEMV | Matrix-matrix / matrix-vector product. |
| Broken-word (OOV) token rate | Our h001 metric, as defined in [2026-10-26-h001-smoke](../../../vault/30-experiments/2026-10-26-h001-smoke.md). |

---

## 12. Discussion questions for the team

1. [hypothesis] For block-wise LLaDA with cache, $K = L_g$, prompt 128, on the A100 (Fig. 4a: ≈25 vs ≈28 tok/s at batch 1), the per-forward cost of the DLM is close to that of an ARM decode; for the naive DLM it is not (Fig. 1a: 10000 vs. 3700 ms at $L_g$=128). In the cached setting, is a planner's advantage only in forward-pass count? What else could matter?
2. Which quality-against-speed curve do we plot for Stage 2, and on which axes? [hypothesis: the issue #12 proposal]
3. A `threshold` planner has variable NFE per sequence. How do we report it in a batch without hiding the batch wait?
4. The paper uses fixed K or K = $L_g$. Our planners use adaptive count rules. Which K sweep serves as the control?
5. Do we measure AI and roofline ourselves (with a profiler), or do NFE and wall-clock suffice? If the latter, why?
6. How does Spanish fertility change the cost per word in this comparison?
7. Figs. 2 and 3b do not reconcile with Table 1 under the constants I can derive (§10). Is it worth asking the authors before citing those figures?
8. Do we use the Fig. 5 result (K=16 exceeds the ARM at high batch, but quality drops to 29.7 on GSM8K) as an argument? It needs to be shown with the quality cost next to it.

---

## Verification (what was checked against the PDF)

Checked by agents only; `verified_against_pdf` stays `false` until a human checks it.

- [x] Mechanism: full PDF read, pages 1-11 plus references. Table 1 transcribed from the page-3 image, not the extracted text.
- [x] Results: Tables 2 and 3 and Appendix A are printed values. Figs. 1 and 3: printed labels. Fig. 4 and Fig. 5: **approximate values read off the plot**, marked as such.
- [x] Benchmarks and languages: GSM8K and HumanEval, English. No other benchmark.
- [x] Speed measure: tokens/s (Figs. 4, 5) and milliseconds of runtime (Figs. 1, 3). The paper does not say whether prefill is included. Hardware: A6000 for Figs. 1-3; A100 for Fig. 4; not stated for Fig. 5.
- [x] License: CC BY 4.0 (arXiv abstract page, 2026-10-31).
- [x] Second-agent review: done 2026-10-31 (Sonnet, high effort); its must-fix items were applied. Its Fig. 5 readings for prompts 512/2048 were not re-checked.
- [ ] Human review: pending.

Verification date: 2026-10-31. Verified by: agent (Claude Code), no human review.
