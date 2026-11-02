# Issue #12: Fair comparison between AR models and dLLMs in recent literature

# Written by Claude Opus 5.5, not yet human verified

## Goal

Decide how Stage 2 reports speed, so that our planner comparisons hold up against the dLLM efficiency literature. The Context below summarizes what recent papers do and where our current plan may fall short.

## Context

Labels follow ADR-0007: **sourced** means read in the paper at the section given, **hypothesis** means inference or synthesis not checked. Numbers from papers are reported by their authors, not reproduced by us.

There is no formal standard for comparing autoregressive (AR) models and dLLMs. Reading the papers below, they converge on this: compare **quality against wall-clock speed as a curve**, in two regimes, a single user and a loaded server. Model size is a control, not the metric. [hypothesis: my synthesis of the papers below, not a published standard]

The selling point of dLLMs is latency, but recent papers narrow it to single-user latency. The advantage shrinks or reverses with many concurrent requests. [sourced: Peng et al. §1, §5.3.2; Uno §1, §5.1.3]

### Why batch size decides the comparison

At batch size 1, AR decoding is memory-bound: it reads all weights to produce one token and leaves compute idle. [sourced: Peng et al. §5.2.1] A dLLM fills that idle compute with several positions per forward pass, which is why it can win at batch 1. With many concurrent sequences, AR fills the same compute with other sequences, and its throughput keeps growing with batch size while a full-diffusion dLLM's stays flat. [sourced: Peng et al. §5.1.2]

- **Peng et al., October 2025.** A critique of dLLM efficiency evaluation. AR has higher throughput than full and block diffusion in almost every setting they test. Dual cache and parallel decoding give large gains at batch size 1, but the advantage shrinks as batch grows and falls behind AR. [sourced: §1, §5.1, §5.3.2] Most acceleration papers evaluate only at batch size 1 with fixed output lengths. [sourced: §3]
- **Uno, Sahoo et al., September 2026.** Citing the DiffusionGemma and Nemotron-Labs-Diffusion reports, they state that both dLLMs are slower than their own base AR models at large batch sizes. DiffusionGemma is faster at batch size 1 but has substantially lower accuracy. [sourced: §5.1.3, reported by Uno, not checked against those reports] Their position: "practical acceleration should be evaluated at realistic batch sizes." [sourced: §1]
- **Serving masked dLLMs on real hardware, August 2026.** With LLaDA-8B-Instruct plus the D2F adapter on one H200, only 24% of single-request wall-clock time is GPU compute; the rest is CPU-side dispatch overhead. [sourced: abstract, §IV-C] Benchmarks with generation budgets under 320 tokens understate serving variance. [sourced: abstract, §III-D]

### The protocol these papers point to

[hypothesis: synthesis; each item cites where I saw it]

1. **A curve, not a point.** Report quality against speed and look at the Pareto frontier, since any dLLM can be made faster by giving up quality. [sourced: Lafa Fig. 8; Uno §1]
2. **Wall-clock tokens per second, not tokens per forward.** Forward passes cost different amounts across methods. Lafa reports both metrics for that reason. [sourced: Lafa §3.3]
3. **Batch size 1 and the largest batch that fits.** The first measures per-request latency, the second system throughput. [sourced: Uno §5]
4. **A strong AR baseline.** That means KV cache, an optimized engine, and increasingly speculative decoding, which preserves the AR output distribution. [sourced: Uno §3.1] Uno reports up to 3x over its base AR model, 2.2x at batch size 1 and 1.5x at batch size 64, the largest that fit. [sourced: abstract, §5.1.3] The point: a dLLM has to beat that kind of baseline, not a plain AR model. Uno's authors propose a hybrid of AR and diffusion, so they have a stake in this argument.
5. **Same hardware, same precision, same lengths.** [sourced: Peng et al. §3, on inconsistent settings across papers]

A recent counterexample: an October 2026 energy study reports that LLaDA-8B and Dream-7B use about half the joules per token of cached AR models at long outputs, while AR wins about 4x at 10-token outputs. [sourced: abstract, §4] It uses one fixed prompt, plain transformers without an optimized engine, and does not evaluate output quality; the authors state this in their limitations. [sourced: §5]

**FLOPs.** FLOPs alone do not decide inference speed: dLLMs often need more operations per token than AR and can still win in wall-clock at small batch. Peng et al. recommend reporting FLOPs per token next to throughput. [sourced: Peng et al. §3] For training, FLOPs are the comparison axis. An October 2026 paper revisits the widely quoted claim that a masked diffusion model needs 16x the training compute of an AR model to match its likelihood: [sourced: Wang et al., abstract, §1]

| Protocol | Training compute multiple vs AR |
|---|---|
| Original study, scored with the ELBO | 16x |
| Exact likelihood | 12.8x |
| Encoder-decoder block diffusion, block size 32 | 7.8x |
| Same, block size 4 | 3.0x |

Training a dLLM is still more expensive, but by much less than the 16x figure suggests. [sourced: same]

### What this implies for this repo

- **Stage 1 is fine as designed.** H-001 does not compare against AR, and using tokens per step as the exposure variable fits its question. [sourced: `vault/20-hypotheses/H-001-co-reveal-broken-words.md`, preregistration]
- **Stage 2 has a gap.** The Stage 2 map defines the frontier as quality against real forward passes, and AGENTS.md asks for wall-clock or FLOP-weighted cost only when there is a KV cache. Neither mentions batch size. [sourced: `vault/50-maps/stage-2-efficient-planners.md`, AGENTS.md] Fewer forward passes need not mean lower latency if most of the time is dispatch overhead, as in the serving study. Whether that holds for our harness is unmeasured. [hypothesis]
- **Batching and `threshold`.** With batching, a `threshold` count rule makes each sequence finish after a different number of steps. The batch waits for the slowest one, so part of the forward-pass savings is lost. [hypothesis: mine, not found in the papers]

## Research before doing

- [ ] Update `vault/10-research/investigations/2026-10-17-compute-accounting.md` instead of writing a new note, or explain why a new one is needed.

## Acceptance criteria

- [ ] A team member checks each sourced claim above against the paper and fixes any label that is wrong.
- [ ] The Stage 2 protocol states which speed metric it reports (wall-clock tokens per second, forward passes, or both), at which batch sizes, and on which hardware.
- [ ] The protocol states whether an AR baseline is in scope and which one: plain KV cache, an optimized engine, or speculative decoding. "Out of scope" with a reason is a valid answer.
- [ ] The batching hypothesis for `threshold` is added to `vault/50-maps/open-questions.md` or dropped with a reason.

## Notes

- Related: #13 (which datasets the planner literature evaluates on).
- Papers and what was read:
  - [How Efficient Are Diffusion Language Models? (Peng et al., 2510.18480)](https://arxiv.org/abs/2510.18480): §1, §3, §5.1, §5.2.1, §5.3.
  - [Unlocking Lossless Speedups in LLMs via Discrete Diffusion, Uno (2609.04010)](https://arxiv.org/abs/2609.04010): §1, §3.1, §5, §5.1.3.
  - [Serving Masked Diffusion LLMs: Characterization from Real Hardware (2608.23807)](https://arxiv.org/abs/2608.23807): abstract, §I, §III-D, §IV-C.
  - [Large Flow Language Models, Lafa (2610.28559)](https://arxiv.org/abs/2610.28559): §3.3, App. C.2.
  - [Revisiting the 16x Pretraining Compute Gap (2610.17590)](https://arxiv.org/abs/2610.17590): abstract, §1.
  - [Energy Consumption Analysis of Discrete Diffusion and AR LMs (2610.19855)](https://arxiv.org/abs/2610.19855): §3, §4, §5.
  - Abstract only: [Beyond Next-Token Prediction (2510.04146)](https://arxiv.org/abs/2510.04146), [Denoising Surface (2610.00499)](https://arxiv.org/abs/2610.00499), [FOCUS (2601.23278)](https://arxiv.org/abs/2601.23278).


## Comments
--
cc @CiroVilmer @FrancoSandri @balta2205 @Lolodoor
--
