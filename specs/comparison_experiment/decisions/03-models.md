# Comparison experiment: models, AR baselines and decoding settings (decision point 3)

> Orchestrator phase of issue #14; follows `01-experiments-and-questions.md` and `02-metrics.md`.
>
> - **Created:** 2026-11-02 by Claude Code.
> - **Research:** `vault/10-research/investigations/2026-11-02-comparison-models.md`.
> - **Status labels:** as in file 01. Each item carries its own label; unlabelled items are [proposed].
> - **Ciro's decisions so far (2026-11-02):**
>   - Small models (Fast-dLLM v2 1.5B, Qwen3-0.6B MDLM, Qwen2.5-1.5B-Instruct, Qwen3-0.6B) are removed from the plan, including the pilot.
>   - The LLaDA partner stays **Llama-3-8B-Instruct**, the LLaDA paper's own comparison. The Llama 3 card's "intended for English" goes into the spec as a stated caveat.
>   - LLaDA runs as **full (pure) diffusion, not semi-AR blocks**. Its parameters are pending a subagent reading the LLaDA paper.
>   - **SDAR is removed.** Nemotron-Labs-Diffusion stays as the second block-diffusion model, behind the GPU gate. Reason: same-weights AR mode, a different tokenizer, and no code patching. SDAR would repeat Fast-dLLM v2's tokenizer and block regime.
>   - No reference-cell runs in E2.

## 1. Model pairs

| Tier | dLLM | Family | AR baseline | Pair type | Enters |
|---|---|---|---|---|---|
| 1 | Fast-dLLM v2 7B | block diffusion | Qwen2.5-7B-Instruct | same-model conversion (+ extra SFT data) | E0, E2 (all), E3a-1, E3a-2, E3b |
| 1 | LLaDA-8B-Instruct | full canvas (pure diffusion), from scratch, own tokenizer | Llama-3-8B-Instruct [decided: Ciro] | size match | E0, E2 (all; batch sweep until OOM), E3a-1, E3b; E3a-2 if budget allows |
| 1 for E2 quality, 2 for E3 | Dream-v0-Instruct-7B | full canvas, from Qwen2.5-7B | Qwen2.5-7B-Instruct (shared) | same base, different post-training | E0, E2 Q2.1, Q2.3 at batch 1 and the Q2.4 batch sweep (its speed points, §2) [decided: Ciro, 2026-11-02, spec review; corrects "no batch sweep", which contradicted `04` §7]; E3 tier 2 |
| Gated candidate | Nemotron-Labs-Diffusion-8B | block diffusion (block 32) | **its own AR mode (same weights)** | same weights | If the gate passes: E0, E2 incl. Q2.8; E3a tier 2 |
| ~~Dev / pilot~~ | ~~Fast-dLLM v2 1.5B; Qwen3-0.6B MDLM~~ | — | ~~Qwen2.5-1.5B-Instruct; Qwen3-0.6B~~ | — | **Removed from the plan** [decided: Ciro, 2026-11-02]. The results that matter are those of the large models, so small models are not part of this experiment. That includes the pilot, which runs on the large models. |

**Llama-3.1 instead of Llama-3 (not adopted; recorded as a caveat):**
- Meta's Llama 3 card states English as the intended language and lists other languages as out of scope.
- The Llama 3.1 card lists Spanish among its supported languages.
- Peng et al. (2510.18480) use Llama-3.1-8B-Instruct.

[sourced: model cards and paper, via subagent] It needs gated access and a ~16 GB download, so ask first.

**Nemotron gate:** a human-run GPU smoke test of `ar_generate` and `generate` on real weights (17 GB; the 3B at 7.7 GB could go first), plus a parity test of our adapter against both.
- CPU checks found it loads on our pinned `transformers==4.57.6` [measured by subagent: meta-device config, tokenizer, tiny random-weight model].
- Its license allows research, publication and a private repo.

**Excluded:**
- **SDAR-8B-Chat [decided: Ciro, 2026-11-02]:** needs a patched copy of its code on our stack, and repeats Fast-dLLM v2's tokenizer and block regime.
- **LLaDA-1.5:** same architecture and tokenizer as LLaDA; it would only check robustness, at the cost of a full 8B sweep.
- **LLaDA2.x-mini (~32.5 GB) and DiffusionGemma (~52 GB):** do not fit in bf16 on 24 GB.
- **DreamReasoner-8B:** one paper, saved with transformers 5.7.
- **dParallel:** a distilled few-step model.
- **SDAR 1.7B/4B:** sensitive to block size.
- **LLaDA-MoE.**

## 2. Speed points and decoding per model (current, consolidated 2026-11-02)

This table replaces the earlier version, which had a "reference cell" column and a block-32 LLaDA row.
- **Speed points:** the settings each dLLM is run at. Together they form its quality-vs-cost curve; there is no separate reference run (decided).
  - **No one-token-per-step point in E2** [decided: Ciro, 2026-11-02, spec session; consistency fix]. The τ = 1.0 point of Fast-dLLM v2 and the `threshold=None` (k = 1) point of Nemotron are dropped: they were one token per step under another name. Fast-dLLM v2 and Nemotron run at τ = 0.9 only, so in E2 each is one point, not a curve. LLaDA and Dream keep two points (2 and 4 tokens per step).
- **Primary point:** the single setting used for the decision rules of Q2.1, Q2.3 and Q2.4.
  - **Decided:** τ = 0.9 for Fast-dLLM v2 and Nemotron [decided: Ciro, 2026-11-02].
  - **Rejected:** 1 token per step for LLaDA and Dream [rejected: Ciro, 2026-11-02: "a dLLM without its advantages"; the result is known in advance, since without a KV cache it is slower].
  - **Proposed for LLaDA and Dream:** 2 tokens per step, the parallel setting that loses least in the only published curve. For LLaDA Base, Fig. 5, GSM8K: 70 → 65.5 at 2 tokens per step and 52 at 4 [sourced, approximate reading, via subagent]. The pilot checks the Instruct quality at 2 tokens per step. Decided [decided: Ciro, 2026-11-02].
  - **1 token per step:** stays only as the k = 1 point of E3a. E2's tables and figures do not show it [decided: Ciro, 2026-11-02, spec session: one-token-per-step settings prove nothing in the dLLM vs AR comparison; this replaces "E2 can plot it from those runs"].
- **E3a:** keeps k = 1 in its own sweep (decided).

| Model | Canvas / block | Count rule and speed points | Primary point | Decoding | Source |
|---|---|---|---|---|---|
| Fast-dLLM v2 7B | block 32, sub-block 8, prefix KV cache, stops at `<|im_end|>` | confidence threshold, τ = 0.9 only: the setting the authors select for speed (Fig. 4; Fig. 5 batch sweep) [decided: Ciro, 2026-11-02]. Caveat: the paper's Table 1 scores use threshold 1, i.e. parallel decoding off (§4.1, App. A.4) [sourced: 2509.26328, read in the PDF], so our τ = 0.9 scores are not directly comparable to Table 1 | τ = 0.9 [decided] | greedy | remote `generate()` L653-666, L810-812; card; paper §4, Fig. 4 |
| LLaDA-8B-Instruct | **pure diffusion: block = generation length**; no KV cache; EOS-confidence suppression per task (§4) | fixed tokens per step, low-confidence order: 2 and 4 tokens per step in E2 (1 token per step only in E3a, k = 1). Optional: block 32 + threshold 0.9 (E2 only, if budget allows) | 2 tokens per step [decided] | greedy, T 0, no CFG | §4 of this file |
| Dream-v0-Instruct-7B | full canvas (no blocks), no KV cache, 2048-token context | top-k schedule, entropy order: 2 and 4 tokens per step in E2 (1 token per step only if Dream enters E3) | 2 tokens per step [decided] | sampled: T 0.1, top-p 0.9, top-k 50; 2 seeds, the same seed per item in every cell | `eval_instruct/eval.sh`; issue #56 |
| Nemotron-Labs-Diffusion-8B (gated) | block 32, position 0 of each block forced by the AR head, exact KV cache between blocks | confidence threshold 0.9 only [decided: Ciro, 2026-11-02]. The paper gives no accuracy per threshold for the text model; Table 5 reports diffusion mode at 2.57 tokens per forward without stating the threshold [sourced: 2607.05722 §6.1, Table 5, via subagent reading the PDF] | τ = 0.9 [decided] | greedy | card; remote code L412, L442, L835-862 |
| AR baselines (Qwen2.5-7B-Instruct, Llama-3-8B-Instruct, Nemotron AR mode) | — | one token per forward, KV cache, HF `generate` (plus our loop as a check) | — | greedy | file 01, Q2.7 |

**Consequences for the current harness and configs:**
- **LLaDA:** the pilot runs block 32 with EOS suppression on (`models/llada.py` L51 default), a combination no source documents. Switch it to per-task suppression as in §4 (pure diffusion, as decided).
- **Dream:** greedy is not a valid setting. Temperature 0 collapses the instruct model (issue #56). Dream is therefore the only sampled model, and its comparisons with greedy AR carry that caveat.
- **Wall clock without Fast-dLLM v1 caching:** LLaDA and Dream have no KV cache in our harness, so their timing is the uncached cost. Porting the v1 cache is out of scope. It is approximate, and AGENTS.md would then require FLOP-weighted or wall-clock reporting.

## 3. Shortfall rule for E3b [decided: Ciro, 2026-11-02: option A] (open since 2026-10-17 in `vault/50-maps/open-questions.md`)

When a grouping arm leaves fewer than k eligible positions in a step, the step reveals fewer.
- **Decided, option A** [decided: Ciro, 2026-11-02]: reveal fewer and report the shortfall and the resulting NFE per arm.
- **The alternative,** filling up to k with other positions, changes what the planner is.

## 4. LLaDA-8B-Instruct under pure diffusion

> Research: a subagent read the LLaDA paper (2502.09992, App. B), `EVAL.md`, `generate.py` and `chat.py`, Kim, Peng, Fast-dLLM v1 and Jazbec et al., 2026-11-02. Not human-reviewed. It supersedes the LLaDA row of §2.

### What the sources say [sourced, via subagent]

**The authors' setting.** It is the authors' own scoring setting for LLaDA-8B-Instruct (EVAL.md, App. B.6):
- block = generation length, steps = generation length (one token per step);
- low-confidence remasking, temperature 0, no CFG.

**EOS-confidence suppression is set per task, and only under pure diffusion:**
- on for GSM8K, Math, GPQA, MBPP;
- `logits_eos_inf` for HumanEval;
- off for MMLU, MMLU-Pro, HellaSwag, ARC-C.

The reason: SFT padding with EOS makes pure diffusion produce "extremely short generations" (B.1, B.4).

**Pure diffusion vs block 32 (Instruct, Table 8 / EVAL.md):**

| Benchmark | Pure diffusion | Block 32 | Better |
|---|---|---|---|
| GSM8K | 69.4 | 77.5 | block 32 |
| Math | 31.9 | 42.2 (not confirmable: Table 8 prints 42.2 in the block-32 row, but §3 pairs 42.2 with GSM8K 78.6, which App. B.4 places at block length 8; erratum note 2026-11-02, spec re-review) | block 32? |
| HumanEval | 49.4 | 46.3 | pure |
| MBPP | 41.0 | 34.2 | pure |
| GPQA | 33.3 | 31.3 | pure |
| MMLU-Pro | 37.0 | 34.8 | pure |
| ARC-C | 88.5 | 85.4 | pure |

**Several tokens per step.**
- There are no published Instruct results at 2, 4 or 8 tokens per step under pure diffusion with EOS suppression.
- Base model, Fig. 5 (approximate reading), GSM8K: 70 → 65.5 → 52 → 22 at 1/2/4/8 tokens per step.

**Threshold under pure diffusion collapses.** Jazbec et al. 2512.09106:
- Fast-dLLM threshold at block 256 peaks at 38.7 on GSM8K, vs 79.7 at block 32.
- Random unmasking reaches 51.6.
- Confidence heuristics outside semi-AR "can degrade below that of a random unmasking".

**What the dLLM-vs-AR efficiency papers run** (Fast-dLLM, Kim, Peng): block 32, with KV caching for speed.

**Our harness:** no KV cache. Pure diffusion and block 32 therefore cost the same per forward pass at equal canvas length.

### Configuration [decided: Ciro, 2026-11-02]

| Setting | Proposal |
|---|---|
| Canvas | Pure diffusion: block = generation length |
| Count rule | Fixed tokens per step, low-confidence order (the authors' remasking) |
| Points | E2: 2 tokens per step (primary) and 4. 1 token per step (the authors' quality setting) only as E3a's k = 1 point (consistency fix 2026-11-02) |
| Decoding | Greedy, temperature 0, no CFG |
| EOS suppression | Per task, as EVAL.md: on for math; off for multiple choice (MMLU-ProX). No source exists for IFEval or translation, so the pilot decides there |
| Threshold | Not used under pure diffusion: the evidence above shows it collapses |
| Optional extra point | Block 32 with threshold 0.9: the Fast-dLLM / Kim / Peng setting, as a literature-comparable fast point in E2 only. Ciro approved without excluding it; kept optional, run if budget allows [agent's call] |
| Pilot checks | Quality at 2 and 4 tokens per step with suppression on. A possible one-token-per-forward EOS tail when threshold and suppression are combined [hypothesis, from code] |

### Dream-v0-Instruct-7B
Same pattern:
- The authors' recipe is one token per step (`diffusion_steps = max_new_tokens`).
- Fewer steps is the documented way to go faster (README).
- Points: 2 tokens per step (primary) and 4 in E2; 1 token per step only if Dream enters E3 (k = 1). Sampled recipe: entropy order, T 0.1, top-p 0.9, 2 seeds [decided: Ciro, 2026-11-02; E2 points per the later primary-point decision].
