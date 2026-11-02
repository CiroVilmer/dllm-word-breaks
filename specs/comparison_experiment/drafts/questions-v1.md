# Experiment questions, draft v1 (orchestrator phase of issue #14)

Status: draft by the orchestrating agent, 2026-10-31. Not approved by the human. To be judged.

## Shared setup (assumed by every question)

- **Hardware:** Google Cloud VM with one NVIDIA L4 24 GB, bf16. A larger GPU only if a question cannot be answered on the L4 and the upgrade is recorded.
- **Models (final set decided later):**
  - dLLMs: Fast-dLLM v2 7B (block diffusion), LLaDA-8B-Instruct and Dream-v0-Instruct-7B (full canvas).
  - Dev proxies: Fast-dLLM v2 1.5B and Qwen3-0.6B MDLM.
  - Candidates: SDAR-8B-Chat, Nemotron-Labs-Diffusion-8B.
- **AR counterparts:** Qwen2.5-7B/1.5B-Instruct for Fast-dLLM v2 (same-model conversion), Qwen2.5-7B-Instruct for Dream (same base, different post-training), Llama-3-8B-Instruct for LLaDA (size-only match), Qwen3-0.6B for the MDLM. AR runs greedy with KV cache.
- **Languages:** Spanish (es) and English (en), on the same items (parallel benchmarks). Instructions are in the item's language.
- **Benchmarks and primary metrics:**
  - MGSM, native CoT, 250 items: exact match.
  - IFEval / IFEval_es, 541 items: prompt-level strict accuracy.
  - MMLU-ProX lite, 658 items per language: accuracy.
  - FLORES+ devtest en→es and es→en, ≤ 1012 sentences: chrF++. The output language is the condition.
- **Decoding:** greedy (T = 0), except Dream, which uses the authors' recipe (T 0.1, top-p 0.9, entropy order) with 2 seeds averaged per item.
- **Anchor cell:** each dLLM's lowest-parallelism setting. That is threshold 1.0 for Fast-dLLM v2 and steps = generation length for LLaDA, Dream and the MDLM. It is the authors' quality-reporting setting for all of them.
- **Operating point:** each dLLM's documented default decoding, to be fixed per model with sources (e.g. Fast-dLLM v2 threshold 0.9).
- **Tokens per forward (TPF):** committed tokens / forward passes, both counted in the decode loop, per item.
- **Broken-word rate:** broken words per 100 generated words, split into out-of-vocabulary candidate, splice and adjacent duplicate. Usable for decisions only after validation: precision ≥ 0.80 against human labels, in both es and en.
- **Language fidelity:** line-level pass rate (Language Confusion Benchmark) with fastText LID.
- **Statistics:**
  - Paired bootstrap over items (10,000 resamples), 95% CI.
  - Holm correction across models within a question.
  - Equivalence margin δ per benchmark, fixed after a 50-item pilot (from the measured discordance rate) and before the main run.
- **Generation budget:** set per language from measured natural lengths. Truncation rate is reported.

## E0. Tokenization (CPU on the VM, no model weights)

- **Q0.1** For each tokenizer used by our models, and for the item texts of the four benchmarks in es and en:
  - What fraction of whitespace-delimited words is split into two or more tokens?
  - What is the mean number of tokens per word?
  - Decision: if, for a tokenizer, the es − en difference in that fraction is below 5 percentage points, the word-level arms of E3b are not run for the models using it.
  - The per-item word counts also serve the per-word normalization in E2.
- **Q0.2** Are the tokenizers of each dLLM–AR pair identical (vocabulary, merges, pre-tokenizer, special tokens)?
  - Decision: if not, that pair's es-vs-en contrasts are labelled "tokenizer differs" and left out of pooled conclusions.

## E2. dLLM vs AR: quality, speed and cost, es vs en

- **Q2.1 Quality at the operating point.** For each dLLM–AR pair and each benchmark, compute the per-item score difference dLLM − AR in es and in en.
  - Question: is (dLLM − AR)_es − (dLLM − AR)_en below 0, i.e. does the dLLM lose more relative to its AR in Spanish than in English?
  - Yes: the 95% CI lies entirely below 0. No: the CI lies inside ±δ. Otherwise inconclusive.
  - Secondary, same contrast: language fidelity, broken-word rate, LanguageTool errors per 100 words (within-language deltas only).
  - What changes:
    - If yes, a Spanish-specific loss exists at deployment settings, and E3a measures how much of it comes from parallel decoding.
    - Gate: a dLLM whose es score at the operating point is below a pre-fixed floor is dropped from E3 for that benchmark.
- **Q2.2 Double multilingual tax with an English baseline.** For each dLLM at its operating point, on MGSM and FLORES:
  - Question: are forward passes per generated token higher in es than in en, on the same items? This is paired-by-item; for AR it is 1 by construction.
  - Yes: the CI of the es − en difference lies entirely above 0. No: the CI lies inside ±δ.
  - Also reported: generated tokens per item, es/en ratio.
  - What changes: if yes, dLLM speed measured in English overstates Spanish speed, and every E2 speed result is reported per language.
- **Q2.3 Batch-1 speed and cost.** For each pair and language, at batch 1, measure:
  - per-item latency (p50, p95), seconds per item;
  - generated words/s and tokens/s, forward passes per item;
  - analytic FLOPs per generated word, peak memory.

  The dLLM is measured across its whole count-rule sweep (the E3a grid), with quality reported at every point; the AR is measured once. Questions:
  - At the operating point, is the dLLM's median seconds per item lower than its AR's in each language?
  - Is the speedup (AR p50 / dLLM p50) smaller in es than in en? Decided with a paired CI of the log-ratio difference.
  - What changes: it tells whether the dLLM's single-user latency advantage survives in Spanish on our hardware.
- **Q2.4 Batch scaling.** For pairs whose batching fits on the L4 (Fast-dLLM v2 1.5B/7B vs Qwen2.5; Qwen3-0.6B MDLM vs Qwen3-0.6B):
  - Question: what is the smallest batch B* ∈ {1, 2, 4, 8, 16, 32, 64} at which the AR's system throughput (generated words/s) exceeds the dLLM's at its operating point, per language?
  - Does B* ≤ 4 (as Peng and Kim find) or B* > 32 (as the Fast-dLLM v2 paper reports)?
  - Fast-dLLM v2's sub-block cache is toggled to test whether it explains that conflict.
  - Full-canvas models: B ∈ {1, 2, 4} only, as a check.
  - What changes: it defines in which regime (single user vs server) a dLLM speed claim holds.
- **Q2.5 Stragglers under a threshold count rule.** With static batches of B sequences, define loss(B) = E[max NFE in batch] / E[mean NFE in batch] − 1, per language.
  - It is estimated first by resampling batch-1 NFE distributions (no GPU), then measured with batched decoding.
  - Yes: loss(8) > 10%, and separately whether loss is larger in es.
  - What changes: if yes, the forward-pass savings of threshold at batch 1 overstate its benefit when batched.

## E3a. Amount of parallelism and count rules, es vs en

**Grid, per dLLM:**
- top-k with fixed k ∈ {1, 2, 4, 8}, ordered by confidence, plus random order as a control;
- threshold τ ∈ {1.0, 0.95, 0.9, 0.8, 0.7, 0.5};
- the Fast-dLLM factor rule;
- an EB-Sampler γ grid;
- each model's default.

Block length is fixed per model.

- **Q3a.1 Does parallel decoding degrade Spanish more than English?**
  - Each language is measured against its own anchor: per item, (score_es(cell) − score_es(anchor)) − (score_en(cell) − score_en(anchor)), at matched tokens per forward (fixed k; TPF bins for adaptive rules).
  - Also reported: forward passes per item needed to keep 95% of the anchor score, per language (Sakurai-style "NFE-to-target").
  - Yes: the CI lies below 0 at the highest-parallelism cell, after Holm correction across models, with estimates monotone in parallelism. No: the CI lies inside ±δ.
  - What changes:
    - If yes, parallel decoding is a Spanish-specific problem, and E3b is motivated.
    - If no, the Spanish loss in Q2.1 does not come from parallelism, and E3b is reframed.
- **Q3a.2 Broken words and co-committed pieces** (H-001 on standard benchmarks). Two parts:
  - (i) Does the broken-word rate grow with tokens per forward, more in es than in en?
  - (ii) Within runs, are multi-token words whose pieces were committed in the same forward broken more often than multi-token words whose pieces were committed in different forwards, conditioning on commit confidence?
  - What changes: if (ii) is no, a word-level grouping rule has no mechanism to act on, and E3b's word arms are dropped or reframed.
- **Q3a.3 Do count-rule rankings carry over from English to Spanish?**
  - Rank the training-free count rules by the area under the quality-vs-forwards-per-item curve in each language.
  - Question: is the best English rule within δ of the best Spanish rule (equivalence test)?
  - What changes: if no, published English planner rankings do not transfer.

## E3b. What gets committed together

Arms, all at the same count rule and with realized tokens per forward matched within ±5%:
- `co-reveal` (the reference);
- our `one-per-word`, `word-serial` and `word-gated`;
- `random-paced` as a placebo;
- adjacency controls that ignore words: DUS dilation and SetCommit selection;
- contiguous-prefix controls: PARD for block models, and LSP.

Results are stratified by model family (block vs full canvas).

- **Q3b.1** In es, does a word-level grouping rule get a higher score, or a lower broken-word rate with no score loss, than `co-reveal`?
  - The primary outcome is pre-specified per benchmark.
- **Q3b.2** Is that gain larger than the gain of `random-paced` and of the word-agnostic adjacency controls at the same tokens per forward?
  - If yes, word identity matters beyond adjacency.
  - If no, the effect is generic anti-adjacency, which is already known.
- **Q3b.3** Is the word-level gain larger in es than in en?
- **Q3b.4 (optional)** At matched forwards per item, does preventing broken words (word-level grouping) match repairing them (CoDR remasking)?
  - This is only if the planner-interface change for revocable commits is approved.
