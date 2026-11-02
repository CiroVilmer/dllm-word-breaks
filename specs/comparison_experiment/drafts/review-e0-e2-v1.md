# Review of questions-v1: shared setup, E0 and E2

> An independent reviewer subagent (Opus, medium effort, read-only) wrote this on 2026-10-31. The orchestrator transcribed it from the reviewer's final message, which was not saved to disk, and condensed the wording. The verdicts and evidence labels are the reviewer's. Labels: [S] = read by the reviewer in this task, [H] = inference or arithmetic, [U] = not verified. No human has reviewed it.

## Top findings

1. **Two literature claims in Q2.4 are wrong or shaky.**
   - Kim et al. never find B* ≤ 4. Their block-wise LLaDA runs at K = Lg, one token per step, and stays below the AR model at every batch size. The crossover appears only as extrapolation in App. C [S Kim §3.5, App. C].
   - Fast-dLLM v2 reports the dLLM ahead up to batch 64, not 32 [S §4, text near Fig. 5].
2. **The setup mixes greedy and sampled decoding.** Dream is sampled at T 0.1 with 2 seeds, while the AR runs greedy. That breaks the "same seed and decoding" rule. Dream's `generation_config` default is T = 0 with `alg=origin` [S, vault dream-7b.md, agent-written].
3. **Per-language budgets break Q2.2 for full-canvas models.** With steps = generation length, a longer Spanish budget gives more forward passes in Spanish by construction.
4. **On MGSM, Q2.1 can only detect gaps of about 7–15 pp,** which is larger than any plausible Spanish-specific gap.
5. **The harness cannot measure dLLM speed yet.** The trace loop syncs every forward (`decoding/loop.py:34-40`) and is batch 1 only (`loop.py:253-260`). Q2.3–Q2.5 are blocked on code that does not exist.

## Power

MDE ≈ (z + 0.84) · SD(D) / √n, with Var(D) ≈ 2p(1 − ρ). Assumptions [H]: p (dLLM/AR item disagreement) = 0.15–0.30; ρ (correlation of the es and en deltas) = 0.3–0.5.

| Benchmark | MDE, es−en contrast | Floor for δ (95% CI half-width) |
|---|---|---|
| MGSM (250) | 7–15 pp | 5–8 pp |
| IFEval (541) | 4.7–10 pp | 3.3–5.5 pp |
| MMLU-ProX lite (658) | 4.3–9.4 pp | 3–5 pp |
| FLORES (1012), assuming per-sentence SD(D) of 8–15 chrF++ | 0.7–1.7 chrF++ | 0.5–0.9 chrF++ |

Proposed smallest effect worth acting on [H]: 5 pp accuracy, 2 chrF++. On that basis:
- MGSM cannot decide Q2.1;
- IFEval and MMLU-ProX are borderline;
- FLORES can decide it.

## Shared setup

- **Hardware.** AGENTS.md says shared 4090; the spec says L4. Pick one and record GPU exclusivity.
- **Generation budget.** Use one token cap per model, identical in both languages, set so Spanish truncation stays under 1%. Short budgets hide latency variance [S 2608.23807 §III-D].
- **δ.** Setting δ from pilot discordance is circular. Fix δ now as the smallest effect that matters. Use the pilot only for variance, and state whether its items are dropped.
- **Multiplicity.** Use one primary outcome per question, with Holm over pair × benchmark.
- **MGSM shots.** Native-CoT exemplars differ in length between languages, and prompt length moves throughput [S Peng §5.1]. Record prefill time separately.
- **IFEval_es.** Whether it is fully parallel to IFEval, and whether its checkers handle Spanish word counts, is [U].
- **Full-canvas operating point.** LLaDA and Dream have no documented fast setting, so their operating point = anchor and they lose on speed predictably. Consider Fast-dLLM v1 (threshold 0.9 + cache) as their operating point.
- **Fast-dLLM v2 pair.** It is not a pure same-model conversion: it was fine-tuned on LLaMA-Nemotron data, and the paper's real control is Qwen2.5-7B-Nemo-FT [S §4].

## Per question

| Q | Verdict | Main reasons and proposed rewrite |
|---|---|---|
| Q0.1 | Rewrite | Measure alphabetic words (`\p{L}+`) on FLORES references and on AR anchor outputs, not on item texts. The es−en < 5 pp gate is the wrong precondition; word arms need many multi-token words in Spanish outputs. |
| Q0.2 | Rewrite | Fails by construction, because the dLLMs add mask ids (151665/151666; LLaDA 126336). Define identity as the same ids for benchmark texts and outputs, special tokens excluded. If not identical, compare only per-word metrics. |
| Q2.1 | Rewrite | Add "reverse" as an outcome. Primary outcomes: FLORES and MMLU-ProX, greedy for all models, same cap; MGSM descriptive. Define the gate floor now. Confounds: post-training data, Dream sampling, truncation, LLaDA size-only match. |
| Q2.2 | Rewrite | Restrict to adaptive rules, because forwards are fixed when steps = canvas. Decide on forwards per item (log es − log en) on MGSM; report the decomposition tokens/word × forwards/token. FLORES flips the input language, so it is only a direction contrast. Fayyaz has no English output [S §5, App. D]; Spanish was the cheapest language there (15.7 passes/100 tokens) [S Table D.1]. MDE ≈ 3.5–7% at n = 250, with log-ratio SD 0.2–0.4 [H]. |
| Q2.3 | Rewrite | Run both models in the same loop in timing mode, primary outcome the paired log(dLLM s / AR s) at the operating point per language, plus s/item and s/word. Time the full sweep only for Fast-dLLM v2. Blocked: no timing mode. |
| Q2.4 | Rewrite | Fast-dLLM v2 7B (cache on/off) vs Qwen2.5-7B, MGSM and FLORES, es/en, B up to 64, both models to their stop token. Report a crossover band from ≥ 3 repeats. The cache toggle cannot attribute the Peng/v2 conflict alone, since model, forced length, engine and hardware also differ. Uno ran on Nano-vLLM on an H200 [S], so it is not comparable. |
| Q2.5 | Demote to descriptive | BlockServe already shows stragglers growing with B [S]. Fast-dLLM v2 batches advance block by block in lockstep [S §3], so sum the per-block maximum. AR static batches also wait for their longest sequence, so measure AR too. |

## Missing questions

1. Nemotron same-weights AR mode vs diffusion mode, es vs en.
2. Harness validity gate: the share of wall time that is forward kernels (serving paper: 24% GPU for LLaDA + D2F [S Fig. 9]).
3. AR baseline strength: HF `generate` vs an optimized engine, or an explicit out-of-scope decision.
4. Verbosity: output words per item, dLLM vs AR, es vs en.

## Per-word normalization

- Count words in outputs, up to the first stop, with a fixed word definition.
- The same content takes more words in Spanish, so per-word speed flatters Spanish [H]. For es-vs-en contrasts, use per-item measures on parallel items. Use per word for throughput and for pairs with different tokenizers.

## Minimal E2 tables and plots

| # | Title | Axes or columns | Answers |
|---|---|---|---|
| T1 | Quality, dLLM vs AR, by language | pair, benchmark, lang, dLLM, AR, Δ, es−en contrast [CI], truncation %, words/item | Q2.1 |
| F1 | Quality vs batch-1 latency | x: s/item p50 (log), y: score; dLLM sweep as a line, AR as a point; panels benchmark × lang | Q2.3 |
| F2 | Language cost decomposition (forest plot) | es/en ratios [CI]: tokens/word, forwards/token, forwards/item | Q2.2 |
| F3 | Throughput vs batch | x: B (log2), y: words/s; AR vs dLLM, cache on/off, es/en; B* and OOM marked | Q2.4 |
| T2 | Cost at B = 1 and B = max | s/item p50/p95, words/s, FLOPs/word, peak GB, kernel-time share | Q2.3–2.4, validity |
| F4 | Straggler loss | x: B, y: loss(B); dLLM vs AR, es/en, predicted vs measured | Q2.5 |

## Not verified by the reviewer

- Fast-dLLM v2 Fig. 5 settings (PDF rendering failed).
- The Dream "authors' recipe". The orchestrator notes that `vault/10-research/models/dream-7b.md` L163 cites `eval_instruct/eval.sh` with T 0.1, top-p 0.9, entropy, `diffusion_steps = max_new_tokens`.
- IFEval_es parallelism and checkers; MMLU-ProX lite provenance.
- Tokenizer identity beyond mask ids; L4 numbers.
- Nemotron 8B existence. The orchestrator notes that the 2026-10-31 dLLM candidates note read its `config.json` on HF.
