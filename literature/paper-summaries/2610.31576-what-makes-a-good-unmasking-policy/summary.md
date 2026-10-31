---
type: paper
status: draft
created: 2026-10-31
updated: 2026-10-31
author: ciro
written_by: claude-code
tags: [paper, summary, unmasking-policy, learned-planner, distillation, trajectory-contraction, fast-dllm, lup, learn2pd, nfe, throughput, llada, dream]
stage: 2
source: "Sakurai, Xu & Yoon (2026): What Makes a Good Unmasking Policy? A Controlled Study of Learned Unmasking in Diffusion Language Models. arXiv:2610.31576v1. https://arxiv.org/abs/2610.31576"
arxiv_id: "2610.31576"
verified_against_pdf: false
related: ["[[fast-dllm-v1]]", "[[llada-8b]]", "[[nfe]]", "[[count-rule]]", "[[grouping-rule]]", "[[planner]]", "[[fertility]]", "[[stage-2-efficient-planners]]", "[[open-questions]]", "[[H-001-co-reveal-broken-words]]", "[[2026-10-26-h001-smoke]]", "[[2026-10-28-ar-laptop-smoke]]", "[[ADR-0001-planner-naming]]", "[[ADR-0007-claims-and-evidence]]", "[[glossary]]"]
---

# Sakurai et al. (2026): what makes a good unmasking policy?

> **No human review yet.** An agent (Claude Code) wrote this summary from a full read of the PDF (arXiv v1: 11 pages of main text plus the supplement to page 32). A second agent reviewed it against the PDF (2026-10-31) and its fixes were applied; a human review is still pending. The CC BY 4.0 licence could not be re-checked offline by the reviewer. No conclusion here has been checked by a person.

Claim markers used in this note:

- `[sourced: Sakurai et al. 2026, §x / Fig. y / Table z]`: stated by the paper in the given place. Values read off a plot are marked `approximate reading`.
- `[sourced: Jazbec et al. 2026, §x]`, `[sourced: Bao et al. 2026, §x]`, `[sourced: Wu et al., Fast-dLLM, §x]`: stated by the other papers, read by me in the PDFs in `literature/pdfs/`. Used only for the prerequisites.
- `[measured: link]`: our own measurement, with a link to the experiment note. This note has none; the links in section 11 point to our smoke runs for context only.
- `[hypothesis]`: our interpretation, not verified. Derived arithmetic is marked `[hypothesis: my calculation]`. Numbers I recomputed from the paper's tables are marked the same way.

---

## 1. Record

| Field | Value |
|---|---|
| Title | What Makes a Good Unmasking Policy? A Controlled Study of Learned Unmasking in Diffusion Language Models |
| Authors | Jinya Sakurai (NTU Singapore; A\*STAR IAIC), Xun Xu (A\*STAR IAIC and CFAR), Jaehong Yoon (NTU Singapore). `[sourced: Sakurai et al. 2026, title page]` |
| Version read | arXiv:2610.31576v1 [cs.AI], submitted 22 Oct 2026. `[sourced: title page; arXiv abstract page]` |
| Link | https://arxiv.org/abs/2610.31576. Local PDF: `../../pdfs/2610.31576-what-makes-a-good-unmasking-policy.pdf` (git-ignored). |
| License | **CC BY 4.0.** The arXiv abstract page links its license to `creativecommons.org/licenses/by/4.0/`. Checked 2026-10-31. |
| Venue | None stated. The paper is a preprint. |
| Paper type | Controlled empirical study, plus one new policy called **OnTrack** (856K parameters on LLaDA). `[sourced: Sakurai et al. 2026, §1, §4]` |
| Models | Frozen backbones LLaDA-8B-Instruct (main) and Dream-7B-Instruct (§5.4). `[sourced: §5.1, §5.4]` |
| Reference decoder | Fast-dLLM with confidence threshold 0.9. It produces the reference trajectories used for training. `[sourced: §3.2, App. C.3]` |
| Baselines | Fast-dLLM, EB-Sampler (entropy-bounded), Learn2PD (official checkpoint). LUP and TraceLock are not compared because no trained checkpoints are public. `[sourced: §5.1]` |
| Hardware | One NVIDIA H200 (141 GB). Throughput: bf16 backbone, FlashAttention-2, batch size 1. Training: about 3 h 15 min on one H200. `[sourced: App. C.2, C.5]` |
| Benchmarks | GSM8K and MATH-500 (in-domain math); HumanEval and MBPP (out-of-domain code). `[sourced: §5.1]` |
| Training data | GSM8K train (7,473) and MATH train (7,485 after excluding 15 unparseable answers), concatenated into 14,958 problems. Only the 9,169 reference trajectories with a correct final answer are kept. `[sourced: App. C.1, C.3, Table 9]` |
| Metrics | Accuracy (GSM8K, MATH-500), Pass@1 (HumanEval, MBPP), NFE, and tokens per second (TPS). `[sourced: §5.1]` Evaluation set sizes: GSM8K 1,319; MATH-500 500; HumanEval 164; MBPP 257 (sanitized test split). `[sourced: Table 9, App. C.1]` `[hypothesis: my arithmetic]` One HumanEval problem is 0.61 points of Pass@1 and one MBPP problem is 0.39, so a gap of one or two points on code is only about 2 to 3 HumanEval problems or 3 to 5 MBPP problems. |
| Why we read it | It is the closest recent study to a Stage 2 planner: a learned count rule with a clear teacher, and a matched-compute protocol (NFE against a reference) that we also need. |

---

## 2. The question and why it matters for our project

**The paper's question.** Learned unmasking policies decide which masked positions to commit at each denoising step. Recent learned policies differ in several design choices at once: which positions count as safe to commit (the label), which decoding states the policy is trained on, what the policy observes (its input), and how large the policy is. The authors ask which of these choices matter, and how many forward passes (NFE) a policy must save to pay for its own cost. `[sourced: Sakurai et al. 2026, Abstract, §1, Table 1]`

**The framing.** The authors view a supervised policy as distilling a fixed decoding procedure. The procedure is run on training prompts to get reference trajectories. A teacher turns each state into per-position labels ("may commit / may not"). The policy is trained to imitate the labels. This framing separates three questions: what the teacher labels, on which states the policy imitates it, and what the policy observes. `[sourced: §1, §3.2]`

**Why it matters for us.**

1. **Stage 2 wants a better planner.** A learned count rule is a `threshold` planner with a learned score instead of raw confidence. The paper shows which label and input choices help under a fixed compute budget. See [count-rule](../../../vault/10-research/concepts/count-rule.md) and [planner](../../../vault/10-research/concepts/planner.md).
2. **Stage 2 needs a matched-compute comparison.** The paper's accuracy-at-98/95/90%-of-reference protocol (section 4.9) is a concrete way to compare planners at equal quality. It is one of the reusable parts (section 12).
3. **Issue #12 asks how to report speed.** This paper measures TPS on one H200 at batch size 1, with and without prefix caching, and it profiles the policy's own overhead. It does not study batched serving. That gap matters for our comparison (section 10).
4. **What it does not cover.** No Spanish or other non-English data, no analysis of which positions are co-revealed (adjacent sub-word pieces or not), and no word-level metrics. Our H-001 question is about co-revealed pieces of one word ([H-001](../../../vault/20-hypotheses/H-001-co-reveal-broken-words.md)). This paper cannot answer it.

---

## 3. Prerequisites: what the reader needs from other papers

### 3.1 Masked diffusion decoding in one paragraph

A masked diffusion LM starts with a fully masked answer. At each step the backbone runs one forward pass (one **NFE**) and produces a distribution over the vocabulary for every masked position. A **decoder** then decides which masked positions to *commit* (reveal) with their predicted token. The rest stay masked and are predicted again at the next step. The answer is complete when no position is masked. `[sourced: Sakurai et al. 2026, §3.1]`

Generation is split into **blocks** of 32 positions. A position can be committed only if it lies in the current block. The paper uses block length 32 throughout, with generation length L = 256. `[sourced: §3.1, App. A.3, App. C.3]`

With the one-token-per-step rule ("one-by-one decoding"), NFE = L = 256. Parallel decoders commit several positions per step and therefore need fewer NFE. The question is how many they can commit without damaging the answer. `[sourced: §3.1]`

### 3.2 Fast-dLLM and its threshold rule

Fast-dLLM (Wu et al., arXiv 2505.22618) is a training-free decoder. In each step, inside the current block, it commits every masked position whose confidence is above a threshold τ. The confidence is the largest token probability at that position. If no position is above τ, it commits the single most confident one, so decoding always advances. `[sourced: Wu et al., Fast-dLLM, §3.3]` A full summary is in [the Fast-dLLM summary](../2505.22618-fast-dllm/summary.md).

The default threshold in its experiments is 0.9. `[sourced: Wu et al., Fast-dLLM, §4.1]` Fast-dLLM also uses an approximate KV cache over blocks (a prefix cache or a dual cache). In the paper here the main GSM8K TPS results (Table 17) equal the "no cache" columns of Table 19. The prefix cache appears only in the GSM8K cache study (§5.3, Tables 3, 19, 20) and in the latency profile (Tables 2 and 8). `[sourced: Wu et al., Fast-dLLM, §3.2; Sakurai et al. 2026, §5.3]`

**Worked example (illustrative, my numbers).** Four masked positions in the block have confidences 0.95, 0.40, 0.92, 0.60, and τ = 0.9. Fast-dLLM commits positions 1 and 3 in this step (0.95 and 0.92). Positions 2 and 4 stay masked, and the backbone runs again. If instead the confidences were 0.50, 0.60, 0.70, 0.80, nothing passes τ, so Fast-dLLM commits position 4 alone (the highest, 0.80). `[hypothesis: illustrative arithmetic, not from the paper]`

In this paper, Fast-dLLM at τ = 0.9 has two roles. It is the **teacher** that produces training trajectories, and it is a **baseline** swept over τ. `[sourced: Sakurai et al. 2026, §3.2, §5.1]`

### 3.3 LUP: the RL-trained unmasking policy (Jazbec et al., 2026, arXiv 2512.09106)

LUP is the policy this paper calls "LUP-conf" and "LUP-hidden". Read here: its §3–4. `[sourced: Jazbec et al. 2026, §3.1–3.3, §4.1–4.4]`

- **Input.** For each position, the token confidence c_t, plus the mask vector m_t and the time index t. A small transformer f maps these to logits b_t. Its size is about 300K parameters, below 0.01% of the backbone. `[sourced: Jazbec et al. 2026, §3.2, Fig. 2]`
- **Action.** Each position is committed by a Bernoulli draw with probability σ(b / τ_π). The paper writes the sampling temperature as τ_π. It is not the Fast-dLLM threshold; the two papers use τ for different things. `[sourced: Jazbec et al. 2026, §3.2]`
- **Fallback.** If the sampled action is empty, the position with the highest Bernoulli parameter is committed. This fallback is used only at test time. `[sourced: Jazbec et al. 2026, §3.2]`
- **Training.** GRPO, a group-relative policy gradient. Each prompt gets G sampled trajectories. The reward is multiplicative:

  R(y, y_t) = r(y, y_t) · (1 − (T − t)/T)^α if the answer is finished (at step t = T̂), and 0 otherwise. `[sourced: Jazbec et al. 2026, Eq. 3.1]`

  Here r is 1 for a correct answer, T is the step budget, and α ≥ 0 controls the trade-off between speed and accuracy. In LUP's notation the index t counts down from T (the paper calls the penalty "based on the number of steps, T − T̂"), so T − t̂ is the number of steps used and the factor shrinks as more steps are used. The temperature τ_π is applied only at generation; training samples with σ(b). `[sourced: Jazbec et al. 2026, §3.2, Eq. 3.1, §3.3]` The paper says an additive penalty led to reward hacking: a policy that unmasks everything at once. `[sourced: Jazbec et al. 2026, §3.3, §4.4]`
- **Results.** On LLaDA with block length 32, the learned policies match the Fast-dLLM frontier. With block length 256 (no semi-AR blocks), they degrade less than the heuristics. `[sourced: Jazbec et al. 2026, §4.1, §4.2]`
- **Hidden states.** A 300M-parameter head on the backbone's hidden state performed worse than the confidence-based policy. `[sourced: Jazbec et al. 2026, §4.4]`

### 3.4 Learn2PD (Bao et al., 2026, arXiv 2509.25188)

Learn2PD is a supervised learned filter. Read here: its §3–4. `[sourced: Bao et al. 2026, §3, §4.1]`

- **Oracle.** The Extremely Greedy Parallel (EGP) oracle unmasks a token as soon as its prediction matches the reference. The reference is the answer that LLaDA produces under standard decoding (the footnote to §3.1.2). The introduction also calls it the ground truth. The paper's own wording is not consistent on this point. `[sourced: Bao et al. 2026, §1, §3.1.2, §3.1.3]`
- **Filter.** A two-layer MLP over the per-token confidence. It has 2,112 trainable parameters (§4.1). It is trained with binary cross-entropy to predict whether a token's current prediction matches the reference. At inference, a token is unmasked when the filter's probability is above a threshold. `[sourced: Bao et al. 2026, §3.2, Alg. 1–2, §4.1]`
- **End-of-text.** Learn2PD also introduces End-of-Text Prediction (EoTP): once an end-of-text token is committed, the rest of the sequence is discarded. `[sourced: Bao et al. 2026, §3.3]`

Sakurai et al. classify Learn2PD as using **terminal agreement** labels, **teacher-induced** training states, and **confidence** input. `[sourced: Sakurai et al. 2026, Table 1]`

### 3.4b TraceLock and Table 1 (Sun et al., 2026; not in our PDF folder, so everything here is "as reported by Sakurai et al.")

TraceLock is a supervised policy that derives commitment labels retrospectively from completed decoding traces and uses richer hidden-state inputs. `[sourced: Sakurai et al. 2026, §2]` Table 1 puts the existing methods side by side:

| Method | #Params | Input | Commitment target | Training states |
|---|---|---|---|---|
| Learn2PD | 2.1K | confidence | terminal agreement | teacher-induced |
| TraceLock | 7.5M (estimated from the released configuration; not in the original paper) | hidden states | terminal agreement | reference |
| LUP-conf | 300K | confidence | reinforcement learning | on-policy rollouts |
| LUP-hidden | 300M | hidden states | reinforcement learning | on-policy rollouts |
| Candidates studied here | 331K to 856K | c, h, [c, margin], [c, h] | terminal agreement, contraction | reference, teacher-induced |

`[sourced: Sakurai et al. 2026, Table 1]` The paper's motivation: these methods differ in several axes at once. For example, LUP-hidden underperforms LUP-conf despite roughly 1000x more parameters, so "hidden states help or not" cannot be judged from the reported results. `[sourced: §3.2]`

### 3.5 Measurement words used by the paper

- **NFE** (number of function evaluations): the number of backbone forward passes. The paper writes "Mean NFE" and does not say explicitly how the mean is taken. I read it as the mean per prompt. `[hypothesis: my reading]`
- **TPS**: generated tokens per second of sampler wall-clock time. Special tokens are excluded. `[sourced: Sakurai et al. 2026, App. C.5]`
- **NFE-to-target** (paper's term, Table 27): the smallest measured mean NFE whose accuracy reaches a target. The targets are fractions of a reference accuracy (section 4.9). `[sourced: Sakurai et al. 2026, Table 27 caption]`

---

## 4. Concepts needed, explained from scratch

### 4.1 Two references, kept apart

This paper uses the word "reference" for two different things. Keep them apart when you read it.

1. **Supervision reference (the teacher's trajectories).** Fast-dLLM at τ = 0.9 run on the training prompts. Each run gives a sequence of states s_0, …, s_T, and a final answer. These are the **reference trajectories**. `[sourced: §3.2, App. C.3]`
2. **Accuracy reference (the evaluation target).** One-by-one confidence decoding: one token per step, NFE = 256. Its accuracies are the 100% levels for the targets: GSM8K 78.0, MATH-500 38.8, HumanEval 45.1, MBPP 52.9. `[sourced: §3.2, App. B.1, Table 27 caption]`

Terminal agreement (section 4.4) compares a prediction with the *supervision* reference's final token. The 98/95/90% targets (section 4.9) are fractions of the *accuracy* reference.

### 4.2 What a policy decides, and when

At each step the policy gives every position a commitment score. The positions with a score above threshold are committed in this step. The number of positions per step is not set in advance. It is whatever the threshold yields. My expectation, not the paper's statement: easy parts of the answer commit many tokens at once and hard parts commit few. Sakurai et al. do not report commit counts per step. LUP reports NFE per block for its own policy (Jazbec et al. 2026, Fig. 5). `[hypothesis]` `[sourced: §3.2, A.3]`

The paper's threshold rule has the same shape as Fast-dLLM's, but the score is a learned function of the policy's inputs, not raw confidence. The fallback is the same: if no eligible position passes, the highest-scoring one is committed. `[sourced: §4, Eq. 5 and A.3]`

### 4.3 The distillation view: three choices, plus overhead

The paper's design space has four axes (Table 1 and §3.2):

1. **Target:** what counts as a correct commitment (the label). Options: terminal agreement, or trajectory contraction.
2. **Training states:** where the labels are computed. Options: reference trajectory, or teacher-induced trajectory.
3. **Input:** what the policy sees. Options: confidence c, margin Δ, hidden state h, or combinations.
4. **Capacity and overhead:** how large the policy is, and what it costs per step.

The controlled comparisons hold the other axes fixed (Table 5, section 6.1). `[sourced: Sakurai et al. 2026, §3.2, Table 5]`

### 4.4 Terminal agreement: the label used by Learn2PD and TraceLock

A position is labelled 1 if its current prediction equals the **final token** of the reference trajectory. The label is y = 1[x̂_{t,i} = x*_i], where x*_i is the reference's final token at position i. Put simply: the position will end up with the same token that Fast-dLLM produced, so it is "committable". `[sourced: Sakurai et al. 2026, §3.3, App. B.2]`

The problem is that a correct token is not necessarily safe to commit early. Committing it changes the input to later steps, and that can change predictions at other masked positions. Terminal agreement ignores this. `[sourced: §3.3]`

### 4.5 Trajectory contraction: the paper's label

The fix is to label a commitment as valid only when it lands on a later state of the reference trajectory.

- For a reference state s_t and a later reference state s_u (u > t), the set of positions committed between them is A_{t→u} = M(s_t) \ M(s_u). Here M(s) is the set of masked positions in state s. `[sourced: §3.3, Eq. 11]`
- The commitment is **valid** if committing those positions with their greedy predictions gives exactly s_u: C(s_t, A_{t→u}) = s_u. `[sourced: §3.3, Eq. 1]`
- The target is the set of positions in the furthest valid jump: u* = max{u > t : C(s_t, A_{t→u}) = s_u}, and y_{t,i} = 1[i ∈ A_{t→u*}]. `[sourced: §3.3, Eq. 13–15, App. A.2]`

Validity is monotone in u, so the search can start from the furthest state and stop at the first valid one. The labels need no backbone evaluations beyond the reference trajectory itself. `[sourced: App. A.2, Alg. 1]`

**Worked example: Figure 1(a).** The state s_1 has five masked positions. The model's predictions are "x, is, 5, ·, EOS" and the final output is "x, =, 5, ·, EOS". The table below gives the labels for the five positions.

| Position | Prediction at s_1 | Final output | Terminal agreement | Trajectory contraction |
|---|---|---|---|---|
| x | x | x | 1 | 1 |
| = | is | = | 0 | 0 |
| 5 | 5 | 5 | 1 | 0 |
| · | · | · | 1 | 0 |
| EOS | EOS | EOS | 1 | 1 |

The positions "5" and "·" are predicted correctly, so terminal agreement labels them 1. But the reference trajectory cannot commit them yet. The state reached by committing them without "=" is never visited by the reference, and the figure marks that jump as "cannot jump here: model predicts 'is', not '='". The furthest valid jump from s_1 reaches s_3, which commits x and EOS. The labels are therefore 1 for x and EOS and 0 for "5" and "·". `[sourced: Sakurai et al. 2026, Fig. 1(a), §3.3]`

The paper's own description of the disagreement: the positive terminal labels that contraction rejects are "correct predictions that follow a misprediction in the reference commitment order, so committing them early leads to a state the reference trajectory never visits." `[sourced: §3.3]`

**The 28.7% statistic.** Over all reference trajectories, 28.7% of the terminal-agreement positives violate trajectory contraction. In 56.0% of reference states at least one such violation exists. The fraction is the same on both datasets (28.5% on GSM8K, 29.1% on MATH). `[sourced: App. B.2]`

Read this carefully. It is a statistic over the training labels, not a measured outcome of a decoding run, and it does not depend on NFE. The claim "overly permissive at low NFE" joins this label statistic to the frontiers in Figure 2. That link is the paper's interpretation. `[sourced: §3.3, Finding 1; hypothesis: the causal reading is the paper's interpretation, not measured]`

### 4.6 Training states: reference or teacher-induced

The labels are computed on states, and there are two ways to choose the states.

- **Reference states.** Use every state of the reference trajectory. The oracle is applied at each state, including states the teacher would skip. `[sourced: §3.3]`
- **Teacher-induced states.** Start at s_0, repeatedly commit every positively labelled position, and train only on the states this induced trajectory visits. Under terminal agreement the induced trajectory leaves the reference, so the backbone is run on each induced state and the labels are recomputed. Under contraction the induced states are inherited from the reference. `[sourced: §3.3, App. B.3]`

Figure 1(b) shows the difference. The teacher skips s_2, s_4 and s_5, which reference supervision includes but teacher-induced supervision omits. Table 6 counts the states.

| Training states | #States | Ratio |
|---|---:|---:|
| Reference | 686,052 | 100% |
| Induced (contraction) | 233,309 | 34.0% |
| Induced (terminal agreement) | 174,390 | 25.4% |

`[sourced: Sakurai et al. 2026, Table 6]`

### 4.7 Policy inputs and the network

The candidate inputs are token confidence c_{t,i} = max_v p(x_i = v | s_t), the top-two margin Δ_{t,i} (the gap between the two largest probabilities), and the backbone's final-layer hidden state h_{t,i} (4096 dimensions for LLaDA, 3584 for Dream). `[sourced: §3.4, Eq. 2]`

Each input is projected to a shared width d = 128, and the two projections are added (Eq. 3, App. A.1):

z_{t,i} = W_c c_{t,i} + W_h h_{t,i} (plus biases).

The network f is one DiT-style transformer block (2 attention heads, RoPE positions), conditioned on the mask state m_t and the step t. Its outputs are logits ℓ_{t,i}, and the commitment probability is q_{t,i} = σ(ℓ_{t,i}). `[sourced: §4.1, Eq. 4, 9; App. A.1, Table 4]`

Figure 7 shows the architecture. The confidence path and the hidden-state path are summed before the DiT block. The mask and step enter at the DiT.

![Figure 7 from Sakurai et al., the architecture of the unmasking policy](figures/fig7-policy-architecture.png)

*Figure 7 from Sakurai et al. 2026, arXiv 2610.31576, CC BY 4.0. Cropped from the PDF, content unchanged.*

Figure 7 shows the architecture. Boxes are the operations: a linear map from the confidence (1 → d) and from the hidden state (d_h → d), a sum, a DiT block conditioned on (m_i, t), and the output logit ℓ_i. Green boxes are the inputs. The point is that the hidden-state stream is a separate projection, which is where the extra parameters come from.

**Parameter counts.** Table 7 gives the counts for each input. The confidence-only policy has 331,297 parameters. Adding the 4096-to-128 hidden projection (524,416 parameters) gives 855,713 (Table 4). Table 7 lists the hidden-only policy at 855,457 parameters and the margin policy at 331,425.

| Input | #Params |
|---|---:|
| c_{t,i} | 331,297 |
| h_{t,i} | 855,457 |
| [c_{t,i}, Δ_{t,i}] | 331,425 |
| [c_{t,i}, h_{t,i}] | 855,713 |

`[sourced: Sakurai et al. 2026, Table 7, Table 4]`

Table 4 gives the configuration per backbone. LLaDA: width 128, one DiT block, two heads, confidence path 331,297, hidden projection 524,416, total 855,713. Dream: hidden projection 458,880, total 790,177. `[sourced: App. A.1, Table 4]`

### 4.8 Policy overhead and the break-even reduction

A learned policy runs at every step, next to the backbone. So each step costs the backbone time b plus the policy time p. If the policy adds a fraction o of the backbone time (p = o·b), then:

- The policy-free decoder with N steps takes N · b.
- The policy decoder with N' steps takes N' · (b + p) = N' · b · (1 + o).
- The policy decoder is faster when N' · (1 + o) < N, that is, when the NFE reduction r = 1 − N'/N is greater than

  **r\* = o / (1 + o).**

`[hypothesis: my calculation; the paper's §3.5 uses the same break-even idea, and its "about 28%" matches this formula at o = 39%, see below]`

**Worked numbers from Table 8.** Table 8 gives absolute milliseconds per step on H200, batch size 1, prompt 128, no cache: backbone 16.9 ms, with the 856K policy 18.3 ms. The overhead is 1.4 / 16.9 = 8.3% (Table 2 says +8%). The break-even reduction is:

r\* = 1 − 16.9 / 18.3 = 7.7%.

So an 856K policy must save more than about 7.7% of the NFE to be faster than the policy-free decoder. For the 300M policy at the same setting, 23.3 ms gives r\* = 1 − 16.9 / 23.3 = 27.5%. The paper's "about 28% fewer NFEs" (§3.5) matches the prefix-cache row at 128 tokens (16.0 → 22.2 ms, r\* = 27.9%). `[hypothesis: my calculation from Table 8; the paper's §3.5 wording is sourced]`

Caveat: the paper does not say explicitly which policy-free decoder the NFE is compared against. I assume the same backbone and the same number of steps. `[hypothesis]`

The table below applies the same arithmetic to every row of Table 8. Each cell is the NFE reduction a policy needs to break even, r\* = 1 − base / with-policy.

| Prompt | Cache | Base (ms/step) | 331K | 856K | 7.5M | 300M |
|---|---|---:|---:|---:|---:|---:|
| 128 | None | 16.9 | 8.6% | 7.7% | 8.2% | 27.5% |
| 128 | Prefix | 16.0 | 7.0% | 7.5% | 8.0% | 27.9% |
| 512 | None | 28.0 | 4.8% | 5.4% | 5.4% | 18.8% |
| 512 | Prefix | 16.5 | 6.8% | 8.8% | 7.8% | 27.3% |
| 1024 | None | 45.6 | 3.2% | 3.2% | 3.6% | 12.8% |
| 1024 | Prefix | 18.6 | 7.0% | 6.5% | 7.0% | 25.0% |
| 2048 | None | 85.1 | 1.8% | 2.0% | 2.1% | 7.7% |
| 2048 | Prefix | 23.4 | 5.6% | 5.3% | 5.3% | 20.9% |

`[hypothesis: my calculation from Table 8 (sourced values)]`

Two readings follow.

1. For the three policies up to 7.5M parameters, the largest break-even value across all eight settings is 8.8% (856K, prompt 512, prefix cache). The paper's "about 10%" is therefore a rounded ceiling for these policies. `[hypothesis: my calculation]`
2. The 300M policy needs 21–28% at short and medium prompts with or without cache, and only 8% at the longest uncached prompt. `[hypothesis: my calculation]`

**Table 2 (the paper's own overhead summary).** Overhead of each policy relative to the policy-free step, in percent, from Table 2.

| Prompt | Cache | No policy (ms/step) | 331K | 856K | 7.5M | 300M |
|---|---|---:|---:|---:|---:|---:|
| 128 | None | 16.9 | +10% | +8% | +9% | +38% |
| 128 | Prefix | 16.0 | +8% | +8% | +9% | +39% |
| 512 | None | 28.0 | +5% | +6% | +6% | +23% |
| 512 | Prefix | 16.5 | +7% | +10% | +8% | +37% |
| 1024 | None | 45.6 | +3% | +3% | +4% | +15% |
| 1024 | Prefix | 18.6 | +8% | +7% | +8% | +34% |
| 2048 | None | 85.1 | +2% | +2% | +2% | +8% |
| 2048 | Prefix | 23.4 | +6% | +6% | +6% | +27% |

`[sourced: Sakurai et al. 2026, Table 2]`

Table 2 agrees with the overheads computed from Table 8 to within 0.7 percentage points (the largest gap is the 300M policy at prompt 1024 with prefix cache: 33.3% computed against 34% printed; the paper rounds), so I use the Table 8 milliseconds. Table 8 itself is reproduced in section 6.4.

### 4.9 The accuracy-at-98/95/90% protocol and NFE-to-target

Target levels are fixed fractions of the one-by-one reference accuracy: 98%, 95%, and 90%. For each method, the threshold τ is swept over a fixed grid {0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.94, 0.96, 0.98, 0.99}. EB-Sampler is swept over an entropy budget ε instead. `[sourced: §3.2, App. C.4, Table 12]`

**NFE-to-target** for one method and one target is the smallest measured mean NFE among its operating points whose accuracy reaches the target. There is no interpolation between grid points. `[sourced: Table 27 caption]`

The targets for the LLaDA evaluation are:

| Dataset | Reference acc. | 98% | 95% | 90% |
|---|---:|---:|---:|---:|
| GSM8K | 78.0 | 76.44 | 74.10 | 70.20 |
| MATH-500 | 38.8 | 38.02 | 36.86 | 34.92 |
| HumanEval | 45.1 | 44.20 | 42.84 | 40.59 |
| MBPP | 52.9 | 51.84 | 50.25 | 47.61 |

`[hypothesis: my calculation: reference × fraction]`

The protocol is **not** the same as "highest TPS at a fixed accuracy". Two methods can have different NFE-to-target and still differ in TPS, because the policy overhead and the caching behaviour differ. The paper reports both (section 7).

**Worked example: GSM8K at 98%.** 98% of 78.0 is 76.44.

- OnTrack reaches it first at τ = 0.8, with accuracy 77.0 and mean NFE 42.1. At τ = 0.85 its accuracy is 76.3, below the target. `[sourced: Table 17]`
- Fast-dLLM reaches it first at τ = 0.85, with accuracy 77.0 and mean NFE 65.6. At τ = 0.8 its accuracy is 76.1, below the target. `[sourced: Table 17]`
- The ratio is 65.6 / 42.1 = 1.56. That is the GSM8K 98% entry for Fast-dLLM in Table 27. `[hypothesis: my calculation; matches Table 27]`

I recomputed NFE-to-target from Tables 17 and 18 for both methods and all four datasets. The ratio Fast-dLLM / OnTrack reproduces every Fast-dLLM entry in Table 27 that is not "n.r.", to the second decimal. `[hypothesis: my calculation, see section 7.2]`

---

## 5. How the learned policy works, step by step

### 5.1 Inference (one decode)

For each step t of one decode, the policy does the following. `[sourced: §3.4, §4, App. A.3]`

1. **Backbone forward.** Run the frozen LLaDA on the current state. This is one NFE. It gives a predictive distribution at every masked position.
2. **Features.** For each masked position i, read the confidence c_{t,i}, the margin Δ_{t,i}, and the hidden state h_{t,i} (taken from the same forward pass).
3. **Policy forward.** Compute z_{t,i} = W_c c + W_h h, run the DiT block conditioned on (m_t, t), and get logits ℓ_{t,i} and q_{t,i} = σ(ℓ_{t,i}). This is the per-step cost measured in section 6.4. `[sourced: Table 8 caption]`
4. **Eligible set.** E_t = the masked positions inside the current block.
5. **Commit.** A_t = {i ∈ E_t : q_{t,i} > τ}. If A_t is empty, commit the eligible position with the highest q.
6. **Fill.** Each committed position gets the backbone's top-1 prediction. The others stay masked.
7. Repeat until no position is masked. The total number of backbone forwards is the NFE.

The policy is evaluated at every step, so its cost is paid once per NFE. That is why the overhead analysis in section 4.8 is needed at all.

### 5.2 Training (the teacher and the labels)

1. **Reference trajectories.** Run Fast-dLLM at τ = 0.9 with length 256 and block 32 on the 14,958 training problems. Keep the 9,169 trajectories whose final answer is correct. `[sourced: App. C.3]`
2. **Labels.** For each state s_t of each kept trajectory, compute the trajectory-contraction label using Algorithm 1 (section 4.5). The labels for the reference states are used for training. `[sourced: App. A.2]`
3. **Loss.** Binary cross-entropy between q_{t,i} and y_{t,i}, summed over the masked positions in the eligible set E_t at each state (Eq. 5). `[sourced: §4.2]`
4. **Optimisation.** The backbone stays frozen in bf16. The policy runs in fp32. AdamW with learning rate 3 × 10⁻⁵, β = (0.9, 0.99), weight decay 0.1, cosine schedule, 100 warm-up steps, gradient clipping at 0.2, one epoch, batch 16 per GPU, seed 123. `[sourced: App. C.2, Tables 10–11]`

Table 10 lists the optimizer hyperparameters, and Table 11 the trajectory and numerical configuration.

| Hyperparameter | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 3 × 10⁻⁵ |
| Adam (β₁, β₂) | (0.9, 0.99) |
| Adam ε | 10⁻⁸ |
| Weight decay | 0.1 |
| LR scheduler | cosine decay, 100 warm-up steps |
| Gradient clipping | 0.2 max norm |
| Batch size | 16 per GPU |
| Gradient accumulation | 1 |
| Epochs | 1 |
| Dropout | 0 |
| Seed | 123 |
| Reference decoder | Fast-dLLM, threshold 0.9 |
| Generation length / block length | 256 / 32 |
| Training temperature | 0 (greedy) |
| Backbone / policy precision | bfloat16 / float32 |

`[sourced: Sakurai et al. 2026, Tables 10–11]`

Table 12 gives the commitment rule of each method and the swept parameter.

| Method | Score / commitment rule | Swept parameter |
|---|---|---|
| OnTrack (this paper) | learned policy probability σ(ℓ) > γ | γ |
| Learn2PD | learned filter probability > γ | γ |
| Fast-dLLM | top-1 token probability > γ | γ |
| EB-Sampler | entropy-bounded prefix of confidence-sorted positions | ε |

`[sourced: Sakurai et al. 2026, Table 12]`

---

## 6. The controlled study, section by section

### 6.1 Design: one axis at a time, with one exception

The study holds the backbone (LLaDA-8B-Instruct, frozen), the reference decoder (Fast-dLLM at τ = 0.9), the generation length (256), the block length (32), and the training schedule fixed. All candidates share one architecture, optimizer and schedule. The evaluation is zero-shot. `[sourced: §3.2, App. B.1, App. C.3]`

Table 5 lists which axes are varied in each comparison.

| Section | Varied | Fixed |
|---|---|---|
| §3.3 | label (terminal vs contraction) and training states (reference vs teacher-induced), as a 2 × 2 | input [c, h] |
| §3.4 | policy input (c, h, [c, Δ], [c, h]) | contraction labels, reference states |

`[sourced: Sakurai et al. 2026, Table 5]`

Two caveats for reading the design.

- **The label and the training states are crossed.** The paper calls the 2 × 2 design "one axis at a time", but the two axes are varied together to show their interaction during teacher rollouts. `[sourced: §3.2]`
- **The input study does not fully isolate capacity.** §3.4 says the architecture is kept fixed and only the input projection changes, "to isolate the effect of the input from policy capacity". But the hidden projection adds 524,416 parameters, so the [c, h] policy is 2.6 times the size of the confidence policy. The paper names this cost itself (section 6.3). `[sourced: §3.4, Table 7] [hypothesis: my reading that the input comparison also changes capacity]`

The evaluation sets for the controlled study are GSM8K (in-domain) and MBPP (out-of-domain). The paper also reports MATH-500 and HumanEval in the appendix (Figs. 8–9). `[sourced: §3.2, App. B.6]`

### 6.2 Supervision: the commitment target and the training states

**What the figures show.** Figure 1 (sections 4.5–4.6) explains the labels and the states. Figure 2 shows the four combinations on GSM8K (left) and MBPP (right).

![Figure 1 from Sakurai et al., commitment criterion and training states](figures/fig1-commitment-and-training-states.png)

*Figure 1 from Sakurai et al. 2026, arXiv 2610.31576, CC BY 4.0. Cropped from the PDF, content unchanged.*

**Figure 1 explained.** Panel (a) is the worked example from section 4.5. The first row is the reference's state sequence, s_1 to s_4, with masked positions as [M]. Grey arrows link consecutive states. Under s_2 and s_3 a blue check mark says "s_1 can jump here", and under s_4 an orange cross says "s_1 cannot jump here" because the model predicts "is" where the reference has "=". s_3 is boxed in blue as the furthest reachable state, and a blue curved arrow carries that jump to the contraction label row. In panel (b) the teacher jumps run s_0 to s_1 to s_3 to s_6 (s_6 is terminal). Filled grey dots show the six states reference supervision uses (s_0 to s_5). Teacher-induced supervision uses only s_0, s_1 and s_3 (blue filled dots), and hollow dots mark s_2, s_4 and s_5 as skipped. The two rows at the bottom are the labels: terminal agreement disagrees with trajectory contraction on the "5" and "·" positions (boxed as "labels disagree"). Panel (b) shows the states. The reference (top row) has states s_0 to s_6. The teacher-induced trajectory (second row) makes "teacher jumps" and visits only s_0, s_1, s_3 and s_6. The dots show which states each training regime uses. The teacher skips s_2, s_4 and s_5. `[sourced: Sakurai et al. 2026, Fig. 1]`

![Figure 2 from Sakurai et al., accuracy-NFE frontiers for the 2x2 supervision designs](figures/fig2-supervision-frontiers.png)

*Figure 2 from Sakurai et al. 2026, arXiv 2610.31576, CC BY 4.0. Cropped from the PDF, content unchanged.*

**Figure 2 explained.** Both panels plot accuracy (y, percent) against mean NFE (x, on a log-like scale with ticks at 32, 64, 128, 256). Each line is one of the four combinations, and each point is one threshold. The dotted lines are the reference (Ref) and the 98%, 95% and 90% targets. Faded markers are dominated operating points. Teacher and Reference refer to the training states. Terminal and Contraction refer to the label. The reading the paper gives: replacing terminal agreement with contraction moves the frontier to the left, mainly at low NFE, in both state constructions. On GSM8K the two state constructions are close under contraction. On MBPP, under contraction, the reference states are better, reaching the 98% target at 48.6 NFE (Reference + contraction) against 64.8 (Teacher + contraction). At the 95% and 90% targets the two contraction variants differ little (48.6 against 50.7 NFE in both cases). Under terminal agreement the reference states are not better on MBPP (see the table below). `[sourced: §3.3, Fig. 2]` Values read off the plot are approximate; I use the tables for the numbers below.

**NFE-to-target from Table 13 (my calculation).** The table below applies the section 4.9 rule to the four combinations in Table 13. Values are mean NFE.

| Combination | GSM8K 98% | GSM8K 95% | GSM8K 90% | MBPP 98% | MBPP 95% | MBPP 90% |
|---|---:|---:|---:|---:|---:|---:|
| Teacher + terminal | 55.9 | 46.8 | 37.1 | 100.5 | 70.4 | 56.6 |
| Teacher + contraction | 41.7 | 33.6 | 31.3 | 64.8 | 50.7 | 50.7 |
| Reference + terminal | 51.8 | 39.8 | 33.6 | not reached | 81.3 | 54.1 |
| Reference + contraction | 42.1 | 37.1 | 31.8 | 48.6 | 48.6 | 48.6 |

`[hypothesis: my calculation from Table 13; the 98% MBPP values match the text in §3.3 (48.6 and 64.8)]`

Reading the table: under terminal agreement the picture is mixed. On GSM8K the reference states need fewer NFE at every target (98%: 51.8 against 55.9; 95%: 39.8 against 46.8; 90%: 33.6 against 37.1). On MBPP the teacher-induced states are better at 98% (reached at 100.5 NFE; Reference + terminal never reaches 51.84) and at 95% (70.4 against 81.3), and the reference states are better only at 90% (54.1 against 56.6). Under contraction the two state constructions are close on GSM8K (41.7 against 42.1). The largest effect is the switch from terminal to contraction at 98% on GSM8K (55.9 → 41.7 for teacher states, 51.8 → 42.1 for reference states). The "not reached" entry is because no grid point reaches 51.84: the best reference + terminal point on MBPP is 51.8. `[hypothesis: my calculation]`

**Commitment targets, in one sentence each.**

- Terminal agreement is simple and labels more positions as positive. It is "overly permissive" in the paper's words, because the extra positives include correct tokens that come after a misprediction. `[sourced: §3.3]`
- Trajectory contraction labels only positions in the furthest jump that stays on the reference. It makes the training labels stricter. `[sourced: §3.3]`

**Why contraction helps mainly at low NFE.** The paper's explanation is in section 4.5: the terminal labels include positions that would be committed early into states the reference never visits, and contraction removes them. `[sourced: §3.3]` The statement that the contraction gain is "concentrated at low NFE" is read from Figure 2 and Table 13. `[sourced: §3.3, App. B.6]`

The paper also reports that at the highest targets terminal agreement can be more accurate. On MATH-500, reference + terminal reaches 39.8 at τ = 0.99 and 39.4 at τ = 0.98, above the 38.8 reference. `[sourced: App. B.6, Table 15]` Trajectory contraction is therefore not better everywhere. The paper's Finding 1 says so: the gain is mainly in the low-NFE regime.

**Figure 8 and Table 15 (MATH-500 and HumanEval, App. B.6, not embedded).** On HumanEval, Reference + contraction has the best frontier throughout. It reaches the 90% target with the fewest NFE and is the only configuration that reaches 95% (43.9 accuracy at 176.5 NFE). Reference + terminal never reaches 90% (best accuracy 39.0). On MATH-500 the same combination is best up to the 95% target but saturates just below 98%. The other configurations reach 98% at larger NFE, and Reference + terminal exceeds the reference accuracy. `[sourced: App. B.6, Table 15]`

**Figure 9 and Table 16 (inputs on MATH-500 and HumanEval).** Hidden alone stays below 95% on MATH-500 and below 90% on HumanEval. On MATH-500, Confidence + hidden is best up to 95% but saturates below 98%. Confidence + margin reaches 98% with the fewest NFE and exceeds the reference (39.8 at 122.3 NFE). On HumanEval all confidence-based inputs are comparable up to 90%. Only the margin and hidden combinations reach 95%, and none reaches 98%. So the benefit of adding hidden states is less consistent than on GSM8K and MBPP, and the margin is competitive at the highest targets. `[sourced: §3.4, App. B.6, Table 16]`

`[hypothesis]` Why does the student beat its teacher on NFE? The contraction label allows the policy to jump to the furthest reachable reference state and to skip intermediate ones, which is why it can commit positions the teacher's threshold would not. The paper does not explain its gain over Fast-dLLM in these words, so this remains a hypothesis.

**Finding 1 (sourced).** Trajectory contraction yields a better accuracy–NFE frontier than terminal agreement, mainly in the low-NFE regime. Training on reference trajectories gives a further gain out of domain. `[sourced: §3.3, Finding 1]`

### 6.3 Policy inputs: confidence, margin, hidden state, and their combinations

![Figure 3 from Sakurai et al., accuracy-NFE frontiers for different policy inputs](figures/fig3-policy-input-frontiers.png)

*Figure 3 from Sakurai et al. 2026, arXiv 2610.31576, CC BY 4.0. Cropped from the PDF, content unchanged.*

**Figure 3 explained.** Same axes as Figure 2: accuracy (y) against mean NFE (x), GSM8K on the left and MBPP on the right. The four lines are the four inputs. Confidence is the dark blue line. Hidden is the light blue line with crosses. Confidence plus margin is green. Confidence plus hidden is orange (the OnTrack input). The reading: confidence is a strong low-dimensional signal. Hidden states alone need many more NFE to reach the same accuracy. Adding the margin gives no consistent gain. Combining confidence and hidden states reaches the 98% and 95% targets at the fewest NFE on both tasks. `[sourced: §3.4, Fig. 3]`

**NFE-to-target from Table 14 (my calculation).**

| Input | GSM8K 98% | GSM8K 95% | GSM8K 90% | MBPP 98% | MBPP 95% | MBPP 90% |
|---|---:|---:|---:|---:|---:|---:|
| Confidence (c) | 52.9 | 39.0 | 33.5 | 58.8 | 51.9 | 44.2 |
| Hidden (h) | 105.3 | 51.9 | 51.9 | not reached | 99.4 | 73.1 |
| Confidence + margin | 58.3 | 37.6 | 32.0 | 95.3 | 54.9 | 43.6 |
| Confidence + hidden | 42.1 | 37.1 | 31.8 | 48.6 | 48.6 | 48.6 |

`[hypothesis: my calculation from Table 14; the Confidence + hidden row equals the Reference + contraction row of Table 13, since they are the same configuration]`

The text's example: "42.1 versus 52.9 NFE for confidence alone at the 98% target on GSM8K". The table reproduces it. `[sourced: §3.4]`

**Finding 2 (sourced).** Hidden representations underperform confidence when used alone, but they can complement it. They mainly reduce the NFE needed to reach high accuracy targets, and the gain varies across tasks. `[sourced: §3.4, Finding 2]`

The paper's interpretation: the hidden state is high-dimensional (4096), and a lightweight policy may find it hard to exploit alone. `[sourced: §3.4]` This is a hypothesis of the paper's authors, not something they tested.

**Cost of the hidden input.** Projecting the 4096-dimensional state raises the policy from 331K to 856K parameters. The paper says this cost is "a cost" and then shows it pays off in the throughput analysis only at the policy sizes it tested (section 4.8). `[sourced: §3.4, §3.5]`

**Consistency with LUP.** Jazbec et al. found the hidden-state head worse than the confidence policy, with 300M parameters (section 3.3). The present paper finds hidden states weak alone but useful with confidence, at 856K parameters. The two results agree on the weakness of hidden states alone. `[sourced: Jazbec et al. 2026, §4.4; Sakurai et al. 2026, §3.4]`

### 6.4 Overhead: does the NFE gain survive the policy's cost?

Table 8 gives the absolute per-step latency. The setup is an H200, batch size 1, generation length 256, block length 32, threshold τ = 0.9, and synthetic prompts of 128 to 2048 tokens. Each entry is the median over three decoding runs of the steady-state step time, which includes the backbone forward, the policy forward and the per-step bookkeeping. The 7.5M and 300M policies are randomly initialised, which the paper argues does not bias the timing because the cost depends on architecture and input shape, not on weights. `[sourced: App. B.5, Table 8]`

| Prompt | Cache | No policy | 331K | 856K | 7.5M | 300M |
|---|---|---:|---:|---:|---:|---:|
| 128 | None | 16.9 | 18.5 | 18.3 | 18.4 | 23.3 |
| 128 | Prefix | 16.0 | 17.2 | 17.3 | 17.4 | 22.2 |
| 512 | None | 28.0 | 29.4 | 29.6 | 29.6 | 34.5 |
| 512 | Prefix | 16.5 | 17.7 | 18.1 | 17.9 | 22.7 |
| 1024 | None | 45.6 | 47.1 | 47.1 | 47.3 | 52.3 |
| 1024 | Prefix | 18.6 | 20.0 | 19.9 | 20.0 | 24.8 |
| 2048 | None | 85.1 | 86.7 | 86.8 | 86.9 | 92.2 |
| 2048 | Prefix | 23.4 | 24.8 | 24.7 | 24.7 | 29.6 |

`[sourced: Sakurai et al. 2026, Table 8, ms/step]`

Three facts from the table, with the paper's text.

- Prefix caching cuts the backbone's step time by 73% at 2048 tokens (85.1 → 23.4 ms) and by only 5% at 128 tokens (16.9 → 16.0). `[sourced: §3.5, Table 8; the 73% is the paper's, my check: 1 − 23.4/85.1 = 72.5%]`
- Note on the "No policy" column: App. B.5 says that within each row the backbone latency is the median over all policy configurations, so the first column is a derived backbone-only step time, not a separate policy-free run, and bookkeeping is counted in the policy columns. The break-even numbers in section 4.8 use that median as the policy-free step. `[sourced: App. B.5]` The 331K and 856K policies cost about the same. The 331K policy is even slower in the 128-token uncached row (18.5 against 18.3). The overhead difference between them is within run-to-run noise. `[hypothesis: my reading of Table 8]`
- The 7.5M policy adds about 1.5 ms per step at short prompts. The paper says this is "nearly constant" and "at most 10%" across the tested settings. `[sourced: §3.5]`

**Finding 3 (sourced).** Policies of up to 7.5M parameters can improve throughput with a 10% NFE reduction across prompt lengths and caching. `[sourced: §3.5, Finding 3]`

**What "10%" means.** Section 4.8 computes the exact break-even. For the 856K policy at 128 tokens without cache it is 7.7%, and the largest value over the three smaller policies is 8.8%. "About 10%" is a rounded ceiling. `[hypothesis: my calculation]`

**Worked throughput arithmetic (illustrative, from Table 8).** Suppose the policy-free decoder needs 256 steps at 16.9 ms each, which is 4,326 ms. The 856K policy needs 18.3 ms per step, so it breaks even at 4,326 / 18.3 = 236.4 steps. That is 7.7% fewer steps. The 300M policy needs 4,326 / 23.3 = 185.6 steps, which is 27.5% fewer. `[hypothesis: illustrative arithmetic from Table 8]`

**Where the arithmetic is incomplete.** The break-even uses the per-step time from Table 8 and the NFE of the policy-free decoder. TPS in Table 3 also depends on the number of tokens per answer, which the paper does not report per method. Section 7.3 has the check I could do. `[hypothesis]`

---

## 7. The OnTrack policy and the main results

### 7.1 The OnTrack recipe

The paper combines the three findings into one policy:

- **Supervision** (Finding 1): trajectory-contraction labels on reference trajectories.
- **Input** (Finding 2): confidence plus the projected hidden state [c, h], d = 128.
- **Overhead** (Finding 3): an 856K-parameter policy, about 0.01% of the backbone. The Dream version has 790K. `[sourced: §4, Table 4]`

The result is called OnTrack. The paper evaluates its threshold sweep against Fast-dLLM, EB-Sampler and Learn2PD. `[sourced: §5.1]`

### 7.2 Main results on LLaDA (Figure 4, Table 27)

![Figure 4 from Sakurai et al., accuracy versus NFE and TPS on LLaDA-8B-Instruct](figures/fig4-llada-accuracy-nfe-and-tps.png)

*Figure 4 from Sakurai et al. 2026, arXiv 2610.31576, CC BY 4.0. Cropped from the PDF, content unchanged.*

**Figure 4 explained.** Four columns: GSM8K, MATH-500, HumanEval, MBPP. The top row plots accuracy (y) against mean NFE (x, ticks 32 to 256, log-spaced). The bottom row plots accuracy against tokens per second (x, ticks 64 to 512). The lines are OnTrack (blue circles), Fast-dLLM (green squares), Learn2PD (orange triangles) and EB-Sampler (pink diamonds). The dashed black horizontal line is the reference. The dotted lines are the 98%, 95% and 90% targets. Faded markers are dominated operating points. The top row answers "how many forward passes for this accuracy". The bottom row answers "how many tokens per second at this accuracy", on the same hardware. `[sourced: §5.2, Fig. 4 caption]`

The paper's reading, by dataset (all `[sourced: §5.2]`):

- **GSM8K.** The best frontier. OnTrack reaches 98% of the reference with the fewest NFE.
- **MATH-500.** OnTrack reaches the 95% target with the fewest NFE, but its accuracy saturates just below the 98% target. EB-Sampler and Fast-dLLM exceed the reference at larger NFE.
- **HumanEval.** OnTrack reaches 90% with the fewest NFE. Fast-dLLM is more efficient at 95%, and only Fast-dLLM and EB-Sampler reach 98%.
- **MBPP.** OnTrack reaches 95% and 98% with the fewest NFE. Learn2PD and Fast-dLLM are more efficient at 90%.

**Table 27 (sourced).** NFE speedup of OnTrack over each baseline: baseline NFE divided by OnTrack's NFE to reach the target. Brackets are paired-bootstrap 95% intervals over evaluation problems (10,000 resamples). Bold marks intervals that exclude 1. n.r.: OnTrack does not reach the target. –: neither method does.

| Dataset | Baseline | 90% | 95% | 98% |
|---|---|---|---|---|
| GSM8K | Fast-dLLM | **1.20× [1.11, 1.47]** | **1.25× [1.11, 1.75]** | **1.56× [1.08, 2.10]** |
| GSM8K | Learn2PD | **1.10× [1.08, 1.20]** | **1.40× [1.01, 1.65]** | 1.45× [1.00, 5.00] |
| GSM8K | EB-Sampler | **1.13× [1.04, 1.49]** | **1.28× [1.05, 1.94]** | 1.59× [0.95, 2.52] |
| MATH-500 | Fast-dLLM | **1.25× [1.05, 2.02]** | 1.50× [1.00, 2.02] | n.r. |
| MATH-500 | Learn2PD | 1.18× [0.98, 1.80] | 1.38× [0.96, 1.84] | – |
| MATH-500 | EB-Sampler | 1.18× [0.84, 1.61] | 1.18× [0.84, 1.65] | n.r. |
| HumanEval | Fast-dLLM | 1.15× [0.59, 1.46] | 0.81× [0.57, 1.45] | n.r. |
| HumanEval | Learn2PD | 1.23× [0.75, 2.69] | 1.75× [0.60, 2.73] | – |
| HumanEval | EB-Sampler | 1.26× [0.59, 1.91] | 1.00× [0.58, 1.94] | n.r. |
| MBPP | Fast-dLLM | 0.95× [0.81, 1.26] | 1.14× [0.84, 1.36] | 1.25× [0.83, 1.53] |
| MBPP | Learn2PD | 0.87× [0.83, 1.19] | 1.05× [0.82, 1.33] | 1.05× [0.79, 1.51] |
| MBPP | EB-Sampler | 1.01× [0.95, 1.37] | 1.01× [0.86, 1.40] | 1.34× [0.85, 1.40] |

`[sourced: Sakurai et al. 2026, Table 27; I read it from the page image, because the text extraction scrambled the rows]`

**Verification of Table 27 (my calculation).** I recomputed NFE-to-target from Table 17 (GSM8K, MATH-500) and Table 18 (HumanEval, MBPP) for OnTrack and Fast-dLLM, using the targets in section 4.9. The Fast-dLLM / OnTrack ratios match Table 27:

- GSM8K: 1.56 (98%), 1.25 (95%), 1.20 (90%).
- MATH-500: 1.50 (95%), 1.25 (90%). The 98% entry is n.r. for OnTrack, as in the table.
- HumanEval: 0.81 (95%), 1.15 (90%). The 98% entry is n.r.
- MBPP: 1.25 (98%), 1.14 (95%), 0.95 (90%).

`[hypothesis: my calculation; matches Table 27]`

**What the table says about significance.** The paper's text says the GSM8K NFE gains "exceed evaluation noise against all baselines except EB-Sampler at the 98% target". The table also shows Learn2PD at 98% with the interval [1.00, 5.00], which is not bold. So the exceptions are two baselines, not one (section 13). `[sourced: §5.2, Table 27]`

Every HumanEval and MBPP entry (all columns that have a number, MBPP 98% included) has an interval that includes 1. On MATH-500 only Fast-dLLM at 90% is bold; 95% is [1.00, 2.02], not bold. By the paper's own intervals, then, OnTrack's NFE advantage is significant on GSM8K (7 of 9 entries bold) and in one MATH-500 entry. Elsewhere the "fewest NFE" statements are point estimates. Plain-language note on the method (general bootstrap definition, not a detail from the paper): the evaluation problems are resampled with replacement 10,000 times, the NFE ratio is recomputed each time, and the 2.5th to 97.5th percentiles give the bracket. `[sourced: Table 27 caption and page image; hypothesis: my reading of what the intervals imply]` `[hypothesis: my reading of Table 27]`

**Table 17 check (LLaDA, GSM8K, selected points, sourced).** The table shows accuracy, NFE and TPS at each threshold.

| Method | τ | Accuracy | NFE | TPS |
|---|---:|---:|---:|---:|
| OnTrack | 0.99 | 78.5 | 256.0 | 54 |
| OnTrack | 0.9 | 77.8 | 51.7 | 274 |
| OnTrack | 0.8 | 77.0 | 42.1 | 331 |
| Fast-dLLM | 0.99 | 78.2 | 118.1 | 128 |
| Fast-dLLM | 0.9 | 77.5 | 74.4 | 202 |
| Fast-dLLM | 0.85 | 77.0 | 65.6 | 232 |
| Learn2PD | 0.9 | 73.6 | 43.1 | 342 |
| EB-Sampler | 1 | 75.1 | 47.4 | 313 |

`[sourced: Sakurai et al. 2026, Table 17]`

The row τ = 0.99 shows the threshold is not comparable across methods. OnTrack at τ = 0.99 uses 256 NFE, because its fallback commits one position per step when none passes. Fast-dLLM at τ = 0.99 uses 118.1 NFE. Only the frontiers compare, not the τ values. `[hypothesis: my reading of Table 17]`

### 7.3 Throughput (Table 3)

Table 3 gives the highest measured TPS on GSM8K that still reaches 98% and 95% of the uncached reference, with and without the prefix cache. It is the same measurement as in Table 19 and 20, which list every operating point. `[sourced: Sakurai et al. 2026, Table 3, Tables 19–20]`

| Method | Zero-shot 98% no cache | Zero-shot 98% prefix | Zero-shot 95% no cache | Zero-shot 95% prefix | Four-shot 98% no cache | Four-shot 98% prefix | Four-shot 95% no cache | Four-shot 95% prefix |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OnTrack (ours) | **331** | 249 | **381** | **423** | **121** | **225** | **149** | 241 |
| Fast-dLLM | 232 | **276** | 323 | 349 | 98 | 193 | 122 | 234 |
| Learn2PD | 242 | 253 | 282 | 299 | 92 | 183 | 110 | **247** |
| EB-Sampler | 221 | 234 | 313 | 329 | 120 | 171 | 120 | 231 |

`[sourced: Sakurai et al. 2026, Table 3; bold as in the paper]`

The reference for these targets is the uncached one-by-one run: 78.0 for zero-shot and 79.9 for four-shot. The 98% four-shot target is 78.30 and the 95% target is 75.91. `[sourced: §5.3; hypothesis: targets from the reference]`

**Checking Table 3 against Tables 19 and 20 (my calculation).** Each cell is the highest TPS among operating points whose accuracy reaches the target. A point at 75.9 does not count as reaching 75.91.

- Zero-shot 98% no cache, OnTrack: τ = 0.8 gives 77.0 and TPS 331. τ = 0.7 gives 75.7, which is below 76.44. So 331. `[hypothesis: my calculation]`
- Zero-shot 98% prefix cache, OnTrack: τ = 0.9 gives 77.9 and TPS 249. τ = 0.8 gives 74.7, below target. So 249. `[hypothesis: my calculation]`
- Zero-shot 98% prefix cache, Fast-dLLM: τ = 0.8 gives 76.8 and TPS 276. This is the bold entry, so Fast-dLLM beats OnTrack with caching at 98%. `[hypothesis: my calculation]`
- Four-shot 95% prefix cache, OnTrack: τ = 0.7 gives 75.9 and TPS 267, but 75.9 does not reach 75.91, so the value used is τ = 0.8 with 76.9 and TPS 241. `[hypothesis: my calculation]`

**Reading.** Without caching, OnTrack has the highest TPS in all four no-cache columns. With the prefix cache, OnTrack keeps the lead only in the four-shot 98% column and in zero-shot 95%. Learn2PD has the best four-shot 95% prefix value. The paper's text gives the same story: "with four-shot prompts, our policy remains the fastest at 98%", and with zero-shot prompts "Fast-dLLM overtakes our policy at the 98% accuracy target". `[sourced: §5.3]`

I cannot check the TPS values against the NFE in Table 8 without the average number of generated, non-special tokens per answer. The paper does not report it, so I cannot test the TPS-to-step-time relation. `[hypothesis]`

### 7.4 Prefix caching: where the policy loses accuracy

![Figure 10 from Sakurai et al., accuracy versus throughput on GSM8K with and without prefix caching](figures/fig10-prefix-cache-gsm8k.png)

*Figure 10 from Sakurai et al. 2026, arXiv 2610.31576, CC BY 4.0. Cropped from the PDF, content unchanged.*

**Figure 10 explained.** Two rows (zero-shot on top, four-shot below) and four columns (OnTrack, Fast-dLLM, Learn2PD, EB-Sampler). Each panel plots accuracy (y) against tokens per second (x, ticks 32 to 512). Solid lines are without the prefix cache, dashed lines with it. The horizontal lines mark the reference and the 98%, 95% and 90% thresholds. The reading: caching shifts the curves to the right (more TPS) for every method. In the OnTrack panels the dashed curve sits slightly lower at the same TPS, which is the accuracy sensitivity the paper reports. `[sourced: App. C.6, Fig. 10 caption; the description of the shifts is my reading]`

**What the paper says.** Caching reduces the policy's accuracy by up to about two percentage points, while the baselines are less affected. The drop persists when the policy unmasks one token per step, which means it concerns which tokens are committed, not how many. The paper's hypothesis is that caching perturbs the backbone hidden states that the policy reads. `[sourced: §5.3, §7]`

**My check of "up to about two points".** On zero-shot GSM8K, OnTrack at τ = 0.8 has 77.0 without the cache and 74.7 with it, a drop of 2.3 points. At τ = 0.85 the drop is 1.0. The paper's "about two" is consistent with this. `[hypothesis: my calculation from Table 19]`

### 7.5 Dream-7B-Instruct (Figure 5)

![Figure 5 from Sakurai et al., accuracy versus NFE on Dream-7B-Instruct](figures/fig5-dream-accuracy-nfe.png)

*Figure 5 from Sakurai et al. 2026, arXiv 2610.31576, CC BY 4.0. Cropped from the PDF, content unchanged.*

**Figure 5 explained.** Four panels (GSM8K, MATH-500, HumanEval, MBPP). Each plots accuracy (y) against mean NFE (x). The same four methods and the same reference and target lines as Figure 4. The figure has only the top row, accuracy against NFE. The TPS version is in Tables 21 and 22. The policy was trained separately on Dream with the same data and recipe, giving 790K parameters. `[sourced: §5.4, Fig. 5 caption, Tables 21–22]`

The paper's reading: the best frontier on HumanEval, where OnTrack exceeds the reference with the fewest NFE. It reaches 98% on MATH-500 with the fewest NFE. On GSM8K it reaches 95% with the fewest NFE but saturates slightly below the reference, where Fast-dLLM and EB-Sampler are more accurate at larger NFE. On MBPP all methods perform comparably. `[sourced: §5.4]`

### 7.6 Shifts in length and domain (Figures 6 and 11)

![Figure 6 from Sakurai et al., accuracy-NFE trade-off at generation lengths 128 and 512](figures/fig6-length-transfer.png)

*Figure 6 from Sakurai et al. 2026, arXiv 2610.31576, CC BY 4.0. Cropped from the PDF, content unchanged.*

**Figure 6 explained.** A 2 × 2 layout. The rows are generation length: 128 (top) and 512 (bottom). The columns are GSM8K and MATH-500. The policy was trained at length 256 and evaluated at the other two lengths, with block length still 32. Each panel plots accuracy against mean NFE, with the same four methods and the same lines. At length 512, EoTP (section 8) is applied to all methods, so NFE can be smaller than 512 even for one-by-one decoding. `[sourced: §5.5, App. C.3]`

The paper's reading: the policy keeps its advantage under both length shifts. It gives the best or comparable frontier up to 95% of the reference at both lengths. At length 128 it reaches 98% on MATH-500 with the fewest NFE. At length 512 it saturates below 98% on MATH-500, where Fast-dLLM and EB-Sampler exceed the reference at larger NFE. `[sourced: §5.5]`

![Figure 11 from Sakurai et al., accuracy versus NFE on HumanEval and MBPP at lengths 128 and 512](figures/fig11-length-transfer-humaneval-mbpp.png)

*Figure 11 from Sakurai et al. 2026, arXiv 2610.31576, CC BY 4.0. Cropped from the PDF, content unchanged.*

**Figure 11 explained.** The same layout for the code tasks. Rows: length 128 (top) and 512 (bottom). Columns: HumanEval and MBPP. The paper's reading: when the length shift is combined with the domain shift to code, the policy falls behind Fast-dLLM and EB-Sampler on HumanEval and MBPP. The conclusion is that the policy "tolerates either shift alone but not both". `[sourced: §5.5, App. C.6]`

### 7.7 Where the policy loses to Fast-dLLM (collected)

The paper names these cases. I have added the table references.

1. **High accuracy targets.** MATH-500 on LLaDA saturates just below 98%. GSM8K on Dream saturates just below the reference. Training-free methods reach the reference at larger NFE. `[sourced: §5.2, §5.4, §7]`
2. **95% and 90% on code.** Fast-dLLM is more efficient at 95% on HumanEval (ratio 0.81) and at 90% on MBPP (0.95). `[sourced: Table 27]`
3. **Prefix caching at 98%.** With zero-shot prompts, Fast-dLLM has higher TPS at the 98% target (276 against 249). `[sourced: Table 3]`
4. **Length and domain shift together.** Section 7.6. `[sourced: §5.5]`
5. **Overhead below the break-even.** The policy pays only when the NFE reduction is above its break-even (section 4.8). The paper's statement is that this holds for policies up to 7.5M parameters "across the tested settings". `[sourced: §3.5]`
6. **Training domain.** The policy is trained only on math at length 256 with block 32. The paper says training on several domains and lengths is "a natural remedy" and leaves it to future work. `[sourced: §7]`

---

## 8. Measurement setup

This section lists how the numbers in the paper were measured. It matters for comparing them with our own runs. `[sourced: App. C.3, C.5, B.5, §5.1]`

- **Hardware.** One NVIDIA H200, 141 GB, for throughput and for the latency profile. The paper does not report multi-GPU or multi-request serving.
- **Precision.** The LLaDA backbone runs in bf16 and the policy in fp32. The Dream runs are not separately described.
- **Attention.** FlashAttention-2.
- **Batch size.** 1 for throughput and latency.
- **TPS.** Generated tokens, excluding tokenizer special tokens, divided by the sampler's wall-clock time. The sampler time includes the backbone and the policy, and excludes tokenization, detokenization and answer scoring. Timing is taken with `torch.cuda.synchronize` immediately before and after the sampler call, with a high-resolution host timer. Each prompt is decoded once, with no warm-up runs. Timing is aggregated per dataset as total tokens over total sampler time (a token-weighted average, not a mean of per-prompt rates).
- **Latency profile (Table 8).** Synthetic prompts of 128 to 2048 tokens, median over three decoding runs of the steady-state step time. Separate from the TPS measurement.
- **Decoding.** Greedy decoding. The trajectory-generation temperature is zero.
- **Accuracy scoring.** GSM8K and MATH by extracting the final boxed answer and checking it with math-verify v0.8.0. HumanEval and MBPP with the prompts from lm-eval. Pass@1.
- **EoTP.** Applied to all methods only in the length-transfer runs (L = 512). This is why NFE can be below L there.
- **Seeds and variance.** The policy is trained with seed 123 (Table 10). The paper reports paired bootstrap intervals over evaluation problems (Table 27). I found no report of variance over several training seeds in the text. `[hypothesis: my search of the text; no seed study found]`
- **Code.** The paper says its implementation builds on the public LUP codebase, with its own changes. The first page of the PDF carries a "Code" link, a hyperlink annotation to https://github.com/jinya1013/ontrack. Nobody has opened the repository yet, so whether it includes trained checkpoints is unknown. `[sourced: PDF page 1 link annotation; §8 for the LUP codebase]`

**Consequence for our use.** The TPS values are single-request latency on one H200, not throughput under load. A comparison with our RTX 4090 or laptop numbers needs the same measurement rules, and the overhead of a policy will differ on other hardware. `[hypothesis]`

---

## 9. Conclusions (the paper's)

The paper's conclusions, as stated in §6:

- Trajectory-contraction targets improve the accuracy–NFE frontier, mainly at low NFE, with a further out-of-domain gain from reference trajectories.
- Hidden representations are weak alone but can complement confidence at high accuracy targets.
- Policies of up to 7.5M parameters pay off in throughput once they reduce NFE by more than about 10% in the tested settings.
- The 856K-parameter OnTrack policy reaches moderate accuracy targets with the best or comparable efficiency across two backbones, transfers from math to code, and turns its NFE reductions into throughput gains.

`[sourced: Sakurai et al. 2026, §6]`

---

## 10. Limitations: the paper's, and ours

### 10.1 Stated by the paper (§7)

- **Training and evaluation scope.** Training on math only, at one generation length (256) and one block length (32). The policy transfers to code at the training length and to other lengths on math, but not both at once. Training on multiple domains and lengths is left to future work.
- **High-accuracy regime.** On some tasks (MATH-500 on LLaDA, GSM8K on Dream) the policy saturates just below the reference, even with conservative thresholds. Training-free methods reach the reference at larger NFE. The paper suggests supervision that covers more conservative commitment behaviour.
- **Sensitivity to backbone features.** Prefix caching reduces the policy's accuracy by up to about two points, while the confidence baselines are essentially unaffected. The paper suspects the hidden states, which caching perturbs.
- **Ethics and scope (§8).** Faster inference may enable large-scale generation of misleading content. The paper does not evaluate output safety.

`[sourced: Sakurai et al. 2026, §7, §8]`

### 10.2 Ours (kept separate, all [hypothesis])

1. **Design selection and evaluation on the same test sets.** The controlled comparisons (section 6) evaluate on GSM8K and MBPP test sets. The policy the paper then reports on those same tasks is the winner of that comparison. Table 13 and Table 14 give identical rows for the same configuration, so the runs are shared. The paper does not discuss this selection effect. `[hypothesis: my reading of §3.2, §5.1 and the identical rows in Tables 13, 14 and 17]`
2. **One training seed and no variance across seeds.** The conclusions rest on single training runs (seed 123). The paired bootstrap is over evaluation problems, not training runs. Differences of one or two points between methods could move with another seed. `[hypothesis]`
3. **Grid-based NFE-to-target.** The protocol uses ten threshold values and no interpolation (section 4.9). A different grid could change the NFE-to-target values, and therefore the ratios in Table 27. `[hypothesis]`
4. **Batch size 1 only.** The throughput claims are for single requests. Our issue #12 notes that the advantage of a dLLM often shrinks with batch size. This paper does not test that. `[hypothesis: relation to our issue #12 notes]`
5. **Hardware.** The paper's overhead numbers are for an H200 with an 8B backbone. A smaller backbone, or another GPU, changes the fraction of time the policy takes. `[hypothesis: my reasoning from the formula in section 4.8]`
6. **Quality measure.** Accuracy with greedy decoding. No non-greedy or diversity results are given.
7. **Languages.** English, math and code only. Nothing on Spanish or on any language with high fertility.

---

## 11. Implications for our project [hypothesis]

Every item in this section is a hypothesis.

1. **Our backbones are smaller.** Qwen3-0.6B-MDLM and Fast-dLLM v2 1.5B are much smaller than LLaDA-8B. A fixed-size policy (for example 331K parameters) is a larger fraction of a smaller backbone's step time. The break-even reduction r* = o/(1+o) would then be larger for us, unless the policy's cost also drops. `[hypothesis: my reasoning; not measured]`
2. **Our first measurement should be the policy overhead.** Before a learned planner is worth a comparison at matched compute, we need the per-step cost of the policy on our hardware (the RTX 4090 and the laptop 4050), using the Table 8 procedure: median of several runs, synchronized timing, same prompt length. `[hypothesis]`
3. **The NFE-to-target protocol fits Stage 2.** For each planner family, sweep the threshold or the k, and report the mean NFE at 98%, 95% and 90% of the one-by-one reference accuracy, with a paired bootstrap over prompts. This is the matched-compute comparison Stage 2 needs. `[hypothesis]`
4. **Trajectory-contraction labels could be tested as a supervision choice.** If the team trains a learned planner, a label that accepts only commitments reaching a later reference state would make the policy less willing to commit a later piece of a word before an earlier one. This is a hypothesis about H-001, not supported by the paper, which does not analyse words. `[hypothesis]`
5. **Confidence alone is a strong input.** The paper finds confidence is the main signal and hidden states add gains only at high targets. For a Spanish planner with small backbones this suggests starting with confidence (and perhaps the margin) and adding hidden states only if the overhead budget allows. `[hypothesis: the paper's finding is sourced; the transfer to our models is mine]`
6. **The policy needs retraining per backbone.** The Dream policy is a separate model. Our Stage 2 planners would need their own labels, from our own reference trajectories, and our own tokenizer's behaviour (including fertility). `[hypothesis]`
7. **Caution on cost statements.** The paper's TPS numbers cannot be reproduced without the same token counting and warm-up rules. If we report TPS, we should state the same conditions (section 8). `[hypothesis]`

Our own runs for context (these are not results of this paper): `[measured: ../../../vault/30-experiments/2026-10-26-h001-smoke.md]` (the H-001 smoke test with a `threshold` planner on Fast-dLLM v2 and `top-k` on Qwen3-MDLM), and `[measured: ../../../vault/30-experiments/2026-10-28-ar-laptop-smoke.md]` (AR speed on the laptop, batch 1 to 8).

---

## 12. Relation to our count × grouping taxonomy, and what is reusable

### 12.1 Where the paper's planners fit

Our planner is a count rule × a grouping rule (ADR-0001, provisional). See [count-rule](../../../vault/10-research/concepts/count-rule.md), [grouping-rule](../../../vault/10-research/concepts/grouping-rule.md) and [planner](../../../vault/10-research/concepts/planner.md). The count rules are top-k, threshold and factor. The grouping rules are co-reveal, one-per-word, word-serial, word-gated and random-paced.

| Method in this paper | Count rule (ours) | Grouping rule (ours) | Note |
|---|---|---|---|
| One-by-one decoding (reference) | top-k with k = 1 | not applicable | `[hypothesis: mapping]` |
| Fast-dLLM | threshold (fixed τ) | co-reveal, per-position threshold | Our concept note calls this the baseline. |
| Learn2PD | threshold on a learned filter | co-reveal | Same shape as OnTrack. `[hypothesis]` |
| OnTrack (this paper's policy) | threshold on a learned score σ(ℓ) > τ, with argmax fallback | co-reveal (see 12.2) | Count rule is threshold. `[hypothesis]` |
| EB-Sampler | entropy budget (not in our list) | not stated | Would need a new count-rule name. `[hypothesis]` |
| LUP | stochastic Bernoulli on learned logits (not in our list) | not stated | Not a threshold. `[hypothesis]` |

### 12.2 The grouping question

The policy has **no grouping rule of its own**. The eligible set is the masked positions in the current block, and every eligible position with score above τ is committed. Nothing in the paper groups positions by word, by adjacency or by token type. `[sourced: Sakurai et al. 2026, §3.4, App. A.3]`

Under our taxonomy, a threshold rule with per-position commitment is the `co-reveal` grouping (as in our concept note, the baseline). So the policy co-reveals whatever positions pass the score. That is the same as Fast-dLLM's per-position threshold. `[hypothesis]`

The brief describes the policy as inheriting "Fast-dLLM's adjacent co-reveal". I cannot support the word "adjacent". Fast-dLLM's threshold, as described in its §3.3, is also per-position, with no adjacency rule. Whether the positions the policy co-reveals are adjacent sub-word pieces is not reported in this paper. The LUP paper does report a related number for Fast-dLLM: on GSM8K, semi-AR with block length 32 and 100 samples, about 65% of tokens have their right-adjacent token unmasked in the same step, against about 20% for LUP's RL policy (App. C.1, Fig. 24; the text says the policy "unmasks adjacent tokens much less frequently", also in §4.1). `[sourced: Jazbec et al. 2026, §4.1, App. C.1]` These are adjacent tokens, not pieces of one word. The policy in this paper is supervised, not LUP, so the 20% figure does not transfer. `[hypothesis: relevance to H-001]` Our H-001 question is exactly this, so it would need a measurement with the broken-word metric before any claim. `[hypothesis]`

### 12.3 What is reusable for the Stage 2 matched-compute comparison [hypothesis]

1. **The NFE-to-target protocol** (section 4.9): the reference, the target fractions, the grid, and the paired bootstrap over prompts (Table 27). It gives a frontier-based comparison without assuming one τ means the same thing across planners.
2. **The break-even arithmetic** (section 4.8): report each planner's per-step overhead next to its NFE, and state the break-even reduction. This turns "our planner is cheaper per token" into a checkable statement.
3. **Trajectory-contraction labelling** (section 4.5, Algorithm 1): a label built from one reference trajectory with no extra backbone calls. If we train any learned planner, this is cheap to produce.
4. **The measurement rules** (section 8): synchronized timing, warm-up policy, token counting, and the statement that the TPS is batch-1 latency.
5. **The ablation design** (section 6.1): vary one axis at a time, and state which axes are crossed.

### 12.4 What is not reusable

- The trained policy weights (LLaDA and Dream only). A code link is on page 1 (github.com/jinya1013/ontrack); whether checkpoints are published there is unchecked.
- The result numbers, which are for GSM8K, MATH-500, HumanEval and MBPP on LLaDA and Dream.
- The overhead numbers, which are for an H200 with 8B backbones.
- Any claim about Spanish or about word-level errors.

---

## 13. Discrepancies and open questions

1. **Learn2PD's reference.** Learn2PD's §3.1.2 and §3.1.3 define the reference as LLaDA's standard decoding output. Its §1 calls it the ground truth. The paper here classifies Learn2PD as using terminal agreement. The first reading is consistent with that classification, but the wording in Learn2PD is not. `[sourced: Bao et al. 2026, §1, §3.1.2]`
2. **Significance of the GSM8K gains.** The text says the gains exceed noise against all baselines "except EB-Sampler at the 98% target". Table 27 also shows Learn2PD at 98% with the interval [1.00, 5.00], not bold. Learn2PD is an exception too. `[sourced: §5.2, Table 27]`
3. **Table 2 against Table 8.** The overheads agree to within 0.7 points (rounding). I use Table 8 milliseconds. `[hypothesis: my check]`
4. **The "about 10%" rule.** It is a rounded ceiling. The exact per-row break-even ranges from 1.8% to 8.8% for the three policies up to 7.5M, and it reaches 27.9% for the 300M policy. `[hypothesis: my calculation]`
5. **Baseline for the break-even.** The paper does not say which policy-free run the NFE reduction is measured against. `[hypothesis]`
6. **Capacity in the input study.** §3.4 says the input is isolated from capacity. The hidden projection adds 524,416 parameters. `[sourced: §3.4, Table 4] [hypothesis: my reading]`
7. **The 28.7% statistic.** It is a label statistic over training trajectories and does not depend on NFE. The link to low-NFE accuracy is the paper's interpretation. `[sourced: App. B.2; hypothesis: my reading of the link]`
8. **TraceLock's parameter count.** Table 1 gives 7.5M with a footnote: estimated from the released configuration, not reported in the original paper. `[sourced: Table 1 footnote]`
9. **Table 3 bold mark.** The four-shot 95% prefix-cache column has the best value for Learn2PD (247), not OnTrack (241). The text does not mention this. `[sourced: Table 3; my check of the bold marks]`
10. **Dream's hidden projection.** The Dream policy has 790K parameters (Table 4, §5.4). The hidden projection is 458,880 (3584 × 128 + 128). `[sourced: Table 4; my arithmetic]`
11. **The "Mean NFE" aggregation.** The paper does not define how the mean is taken across prompts or whether the policy's own calls count. `[hypothesis]`
12. **Hardware of the Fig. 5 and Table 21–22 runs.** Not stated in the paper. `[sourced: none found]`

**Open questions for the team.**

- Do we need the policy overhead on our 4050 laptop before any learned planner comparison? `[hypothesis]`
- Which accuracy reference do we use for a Spanish task, given that the one-by-one reference will be defined on our own data? `[hypothesis]`
- Do we compare planners at batch 1 only, or also at a larger batch, as issue #12 asks? `[hypothesis]`

---

## 14. Glossary

| Term | Short definition |
|---|---|
| Accuracy reference | One-by-one confidence decoding (one token per step), the basis of the 98/95/90% targets. |
| Supervision reference | Fast-dLLM at τ = 0.9 trajectories, used to make labels and states. |
| Block | A fixed group of 32 positions; commits happen only inside the current block. |
| Commitment | Revealing a masked position with its predicted token at a step. |
| Commitment score | The policy's per-position probability σ(ℓ). |
| Confidence c | Largest token probability at a position. |
| Margin Δ | Gap between the two largest token probabilities at a position. |
| Trajectory contraction | Label rule: commit only the positions in the furthest jump that lands on a later reference state. |
| Terminal agreement | Label rule: commit a position whose prediction equals the reference's final token. |
| Reference states | Training states taken from every state of the reference trajectory. |
| Teacher-induced states | Training states visited by repeatedly applying the teacher's positive labels. |
| Break-even reduction r\* | The NFE reduction at which a policy's per-step overhead is paid back: o / (1 + o). |
| Overhead o | Policy time per step divided by backbone time per step. |
| NFE | Number of forward passes of the backbone (see section 3.5). |
| NFE-to-target | Smallest measured mean NFE that reaches a target accuracy, with no interpolation. |
| TPS | Generated tokens per second of sampler wall-clock time. |
| EoTP | End-of-Text Prediction: discard everything after a committed end-of-text token. |
| Prefix cache | Fast-dLLM's approximate KV cache that reuses the prefix between blocks. |
| EGP | Extremely Greedy Parallel: Learn2PD's oracle, commit as soon as the prediction is correct. |
| LUP | Learning unmasking policies (Jazbec et al. 2026): RL-trained Bernoulli policy on confidence. |
| GRPO | Group relative policy optimization, the RL method used by LUP. |
| DiT | Diffusion transformer block, used here as the policy's network. |
| c, h, Δ, m, t | Confidence, hidden state, margin, mask state, step index. |
| d | Width of the policy's shared representation (128 in the paper). |

Links to our glossary: `../../../vault/_meta/glossary.md`. Our concept notes: `../../../vault/10-research/concepts/nfe.md`, `../../../vault/10-research/concepts/count-rule.md`, `../../../vault/10-research/concepts/grouping-rule.md`.

---

## 15. Discussion questions for the team

1. The policy's cost is a per-step cost that every NFE pays. For our 0.6B backbone, what is the break-even NFE reduction, measured on our own hardware? `[hypothesis]`
2. Should our Stage 2 comparison use the NFE-to-target protocol with the same reference (one-by-one decoding), and the same four targets? What is the one-by-one reference for a model that is already parallel? `[hypothesis]`
3. The paper's labels are defined on a reference trajectory. For a Spanish planner, what is the reference, and does it inherit the same tokenizer artefacts? `[hypothesis]`
4. The paper finds confidence alone is a strong signal. Do we measure the margin and the entropy before we consider hidden states? `[hypothesis]`
5. The contraction label uses "reaches a later reference state". Would such a label discourage committing the second piece of a word before the first? Can H-001's data answer that? `[hypothesis]`
6. The paper's TPS is batch 1 on an H200. Which batch size do we report for the speed comparison? `[hypothesis: relation to issue #12]`

---

## Verification (what was checked against the PDF)

Checked by agents only. `verified_against_pdf` stays `false` until a human checks it.

- [x] **Full read.** The main text (pp. 1–11), the supplement (pp. 12–32), Tables 1–27 and Figures 1–11 were read in the PDF. Text extraction was used for the body. For the tables that the extraction scrambled (Tables 1, 3, 4, 7, 8, 10–12, 14, 27) I checked the page image.
- [x] **License.** CC BY 4.0, from the arXiv abstract page, checked 2026-10-31.
- [x] **Figures.** Figures 1–7, 10 and 11 cropped at 180 dpi from the PDF and read after cropping. Figures 8 and 9 (MATH-500 and HumanEval ablations) are described in words only, not included.
- [x] **Table 27.** Read from the page image. Recomputed the Fast-dLLM column from Tables 17 and 18; all non-n.r. ratios match.
- [x] **Table 3.** Read from the page image. Checked against Tables 19 and 20 with the strict threshold (75.9 does not reach 75.91).
- [x] **Table 13 and 14 NFE-to-target.** Recomputed for GSM8K and MBPP from the tables; the Conf + hidden row matches the Reference + contraction row, and the text's 42.1 and 52.9 match.
- [x] **Break-even arithmetic.** Checked against Table 8 (all eight rows, four policies) and against the text's "about 28%".
- [x] **Learn2PD and LUP.** Read in their PDFs (§3–4 of LUP, §3–4 of Learn2PD, §3.1–3.3 and §4.1 of Fast-dLLM for the threshold rule).
- [x] **Issue #12.** Read with `gh issue view 12 --json body`. Used for the context in section 2 and section 10.2 only.
- [x] **Second-agent review against the PDF:** done 2026-10-31 (Sonnet, high effort); its fixes were applied. Open from that review: the licence was not re-checked, the loss cited as "Eq. 5" is unnumbered in §4.2, and the Figure 7 description appears twice.
- [ ] **Human review:** pending.

Verification date: 2026-10-31. Verified by: agent (Claude Code), no human review.
