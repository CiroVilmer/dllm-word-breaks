# Comparison experiment spec: dLLMs vs AR models and planners, Spanish vs English (issue #14)

> - **Frozen commit read:** `ea75b8c7b0a9411c96e9d6d0853003cb93a051b0`. Code facts describe the code at that commit.
> - **Written:** 2026-11-02, one shot, by the spec-writer agent, from `specs/comparison_experiment/decisions/01-05`, issues #12-#14 and the research notes listed there. **No human has reviewed this file.**
> - **Companion files (same folder):** `preregistration.md`, `results-schema.md`, `shells.md`, `deviation-log.md`, `paper-numbers-check.md`, `open-decisions.md`.
> - **Labels.**
>   - Status of a design item: **[decided: Ciro, date]** (from the decision files), **[proposed]**, **[pending]**, **[agent's call]** (as in the decision files), and **[proposed: spec-writer]** for defaults this file adds to make a question runnable. Only [decided] items are decisions. Every non-decided item has an entry `OD-n` in `open-decisions.md`.
>   - Evidence for a factual claim (ADR-0007): **[measured: link]**, **[sourced: document, location]** (read by the spec-writer in this run), **[hypothesis]**. "Reported by agent, unverified" marks a claim taken from an agent-written note that I did not re-read in the source. Numbers from papers are "reported by X".
> - **Conflicts.** One conflict between decision files was resolved by Ciro on 2026-11-02 (`reviews/2026-11-02-spec-claude-review.md` §1, D1). `decisions/01` Q2.3 and `decisions/03` §1 had "Dream at batch 1 only, no batch sweep", while `decisions/04` §7 kept the sweep. Ciro kept the sweep; the earlier text is corrected in those files. No `CONFLICT-n` item remains open. Other near-conflicts and how each resolves are in `open-decisions.md` §1.
> - **Planner names** follow ADR-0001 (count rule × grouping rule). Published planners keep their published names.

---

## 0. Summary

| Experiment | What it decides | Models (large only) | Benchmarks | Status |
|---|---|---|---|---|
| E0 | Q0.1: tokens per word and % multi-token words, per tokenizer, es vs en (descriptive) | tokenizers of all models below | FLORES+ devtest references; AR outputs on every benchmark | [decided: Ciro, 2026-11-01] |
| E2 | Q2.1-Q2.9: dLLM vs AR quality, speed and cost, es vs en | Fast-dLLM v2 7B / Qwen2.5-7B-Instruct; LLaDA-8B-Instruct / Llama-3-8B-Instruct; Dream-v0-Instruct-7B / Qwen2.5-7B-Instruct; Nemotron-Labs-Diffusion-8B diffusion / AR mode (gated) | MGSM, MMLU-ProX-Lite, FLORES+, IFEval (block and AR models only) | [decided: Ciro, 2026-11-01] |
| E3a | Q3a.1-Q3a.5: amount of parallelism (top-k k ∈ {1, 2, 4, 8}) and published planners at matched cost, es vs en | Fast-dLLM v2, LLaDA (tier 1); Dream, Nemotron (tier 2) | MGSM, FLORES+, IFEval (block models only) | [decided: Ciro, 2026-11-01] |
| E3b | Q3b.1-Q3b.4: word-level grouping vs `co-reveal` and controls, at top-k k = 4 | Fast-dLLM v2, LLaDA (tier 1, where gates pass); Dream (tier 2) | guards: MGSM + IFEval (block), MGSM + FLORES+ (LLaDA, Dream) | [decided: Ciro, 2026-11-01] |

- **Order:** E0 → E2 → E3a → E3b [decided: Ciro, 2026-10-31]. E1 was removed [decided: Ciro, 2026-10-31].
- **Shared grid:** E2's quality part and E3a run on one shared grid of runs [decided: Ciro, 2026-11-01, `decisions/01` §2]. E2's timing part waits for the harness timing mode and batched dLLM decoding.
- **Hardware:** Google Cloud L4 24 GB for every measurement, never a laptop [decided: Ciro, 2026-10-31].
- **Budget:** the decided tier-1 scope costs about 733-778 L4-hours under the cost model in §12 (base 725 h; plus 8 h for the E3a pilot cells; the upper end adds the FLORES+ bucket, 27 h, and Qwen's second route, 18 h), against about 260-280 available [hypothesis: both numbers]. No decided item is cut here. Cut options are in `open-decisions.md` §4.

---

## 1. How the spec is organized

- §2 fixes what every question shares: models and decoding, benchmarks and protocol, languages, batch size, planners per model, metric definitions, the statistical plan and the smallest detectable effect.
- §3-§6 cover each question in the order E0, E2, E3a, E3b. Each question gives: the question, status, cells, planners, metrics, statistics, smallest detectable effect (SDE) and what changes in the plan for each outcome.
- §7-§17 are the cross-cutting sections that issue #14 asks for.
- Decision rules are stated once in `preregistration.md`; §3-§6 summarize them. Column definitions are stated once in `results-schema.md`.

---

## 2. Shared design

### 2.1 Models, decoding settings and cell names

Only the large models are in scope. Fast-dLLM v2 1.5B, Qwen3-0.6B MDLM, Qwen2.5-1.5B-Instruct and Qwen3-0.6B are excluded from the plan, the pilot included [decided: Ciro, 2026-11-02, `decisions/03` header and §1].
Other models considered and excluded [decided: Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 18 (d)); OD-79]: SDAR-8B-Chat (needs a patched copy of its code and repeats Fast-dLLM v2's tokenizer and block regime); LLaDA-1.5; LLaDA2.x-mini (about 32.5 GB) and DiffusionGemma (about 52 GB), which do not fit in bf16 on 24 GB; DreamReasoner-8B; dParallel; SDAR 1.7B/4B; LLaDA-MoE. Reasons are in `decisions/03` §1.
Dream and Nemotron are tier 2 for E3 [decided: Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 18 (c)); OD-78].

| Cell name | Model (registry key) | Canvas / block | Count rule and speed points | Primary point | Decoding | Seeds |
|---|---|---|---|---|---|---|
| `V2-t0.9` | Fast-dLLM v2 7B (`fast-dllm-v2-7b`) | block 32, sub-block 8, prefix KV cache, sub-block cache off; stops at `<|im_end|>` | `threshold` τ = 0.9 only in E2 [decided: Ciro, 2026-11-02] | τ = 0.9 [decided; the setting the authors adopt, 2509.26328 §4.2] | greedy | one seed (0), recorded; greedy draws nothing |
| `V2-t0.9-sbc` | same | same, sub-block cache **on** | τ = 0.9 | — | greedy | 0 |
| `V2-k{1,2,4,8}` | same | same | `top-k` with fixed k inside the active sub-block (E3a-1) | — | greedy | 0 |
| `LL-k{2,4}` | LLaDA-8B-Instruct (`llada-8b-instruct`) | pure diffusion: block = generation length = token cap; no KV cache; no early exit | fixed tokens per step, low-confidence order (cell name `LL-k`; harness count rule `top-k-schedule`, steps = cap / k; naming in OD-81): k = 2 and 4 in E2 [decided: Ciro, 2026-11-02] | k = 2 tokens per step [decided] | greedy, temperature 0, no CFG | 0 |
| `LL-k{1,8}` | same | same | k = 1 and 8, E3a-1 only (k = 1 is the E3a reference cell) [decided: Ciro, 2026-11-02] | — | greedy | 0 |
| `LL-b32-t0.9` | same | block 32 | `threshold` 0.9, optional extra E2 point, run only if budget allows [agent's call, `decisions/03` §4; OD-27] | — | greedy | 0 |
| `DR-k{2,4}` | Dream-v0-Instruct-7B (`dream-7b-instruct`) | full canvas, no blocks, no KV cache, 2048-token total context; no early exit | `top-k-schedule-dream`, entropy order, steps = cap / k: k = 2 and 4 in E2 [decided: Ciro, 2026-11-02]; batch sweep in Q2.4 [decided, `reviews/2026-11-02-spec-claude-review.md` §1, D1] | k = 2 [decided] | sampled: T 0.1, top-p 0.9 [decided: Ciro, 2026-11-02, `decisions/03` §4]; top-k 50 [proposed: in the `decisions/03` §2 table without a label; it is the harness default `DREAM_TOP_K`, `runs/profiles.py:112-117`; OD-14] | 2 seeds [decided]; values {0, 1} [proposed: spec-writer, OD-15]; the same per-item seed in every cell [decided] |
| `DR-k{1,8}` | same | same | k = 1 and 8, only if Dream enters E3 (tier 2) | — | sampled, as above | {0, 1} |
| `NM-t0.9` | Nemotron-Labs-Diffusion-8B (gated, not in `configs/models.yaml`) | block 32, position 0 of each block forced by the AR head, exact KV cache between blocks | `threshold` 0.9 only [decided: Ciro, 2026-11-02] | τ = 0.9 [decided] | greedy | 0 |
| `NM-ar` | same weights, AR mode (`ar_generate`) | — | one token per forward, KV cache | — | greedy | 0 |
| `NM-k{1,2,4,8}` | same, diffusion mode | block 32 | `top-k`, E3a tier 2 only [agent's call: "Nemotron behaves like Fast-dLLM v2 as a block model", `decisions/01` §5] | — | greedy | 0 |
| `QW-ar` | Qwen2.5-7B-Instruct (`qwen2.5-7b-instruct-ar`) | — | one token per forward, KV cache (`top-k` k = 1, `paradigm: autoregressive`) | — | greedy | 0 |
| `LM-ar` | Llama-3-8B-Instruct (`llama-3-8b-instruct-ar`) | — | same | — | greedy | 0 |

- **AR baselines:** HF `generate` with KV cache, SDPA, bf16, on the same L4, with the same prompts and token cap as the dLLM of the pair, is the primary AR path for timing; the AR through our own decode loop in timing mode is the check [decided: Ciro, 2026-11-02, Q2.7].
- **Where AR quality outputs come from** [proposed: spec-writer, OD-16]: from the trace-mode loop runs (`QW-ar`, `LM-ar` in the bench). Reason: at the frozen commit `generate_greedy` (`models/ar.py`) is used only by the speed script and saves no outputs (reported by the readiness audit §1, agent, unverified). The GPU parity test of our AR loop against HF `generate` passed for two small AR models [measured: `vault/30-experiments/2026-10-28-ar-laptop-smoke.md`, not human-reviewed]; that parity is not yet shown for the 7B/8B models [hypothesis that it holds].
- **Prompt route:** `QW-ar` receives the paired dLLM's rendered prompt ids (`prompt: dllm-ids`); `LM-ar` uses its own chat template (`own-template`) [sourced: `configs/models.yaml` lines 91-93 and 105-106]. The stop sets differ by pair: `[151645]` with Fast-dLLM v2 and `[151645, 151643]` with Dream [sourced: same file]. So `QW-ar` may need one run per pair (`QW-ar@v2`, `QW-ar@dream`) unless the two rendered prompt-id sequences are identical for every item [hypothesis; a CPU tokenizer check decides, OD-17].
- **LLaDA EOS-confidence suppression** is set per task [decided: Ciro, 2026-11-02, `decisions/03` §4]: on for MGSM (math); off for MMLU-ProX (multiple choice); no source exists for FLORES, so the pilot decides there (rule in `preregistration.md` §7, OD-18). IFEval is not run on LLaDA. Source: LLaDA App. B.4 and B.6 [sourced, read in the PDF]: the authors zero the EOS confidence for HumanEval, MBPP, GSM8K, MATH and GPQA, and do not for MMLU-Pro or ARC-C.
- **Model revisions:** §8.

### 2.2 Benchmarks and protocol

| Benchmark (short name) | Dataset, split | n per language | Shots | Chat template | Token cap (identical es and en) | Primary score | Notes |
|---|---|---|---|---|---|---|---|
| MGSM native CoT (`MGSM-0`) | `juletxara/mgsm`, test | 250 | 0 [decided] | yes [decided] | 512; the pilot may lower it to 384 if Spanish truncation stays below 1% [decided: Ciro, 2026-11-02, `decisions/04` §8] | exact match, `flexible-extract` (last number) [decided] | native-language CoT (`mgsm_native_cot_{es,en}`) |
| MGSM 8-shot (`MGSM-8`, Q2.9 only) | exemplars from `juletxara/mgsm` train (8 per language); items from test | 250 (block and AR models); a fixed 100-item subsample per language for LLaDA and Dream [decided, `decisions/04` §7] | 8, native CoT exemplars [decided] | yes | 512 [decided] | as `MGSM-0` | exemplar rendering: one user turn with the 8 exemplars then the question [proposed: spec-writer, OD-19] |
| MMLU-ProX-Lite (`MMLU`) | `li-lab/MMLU-ProX-Lite`, test | 588 | 0-shot CoT [decided; a recorded divergence from lm-eval's 5-shot] | yes [decided] | 512 [decided] | accuracy with the lm-eval regex [decided] | validation split (70) unused, or used as pilot split for this benchmark [proposed: spec-writer, OD-11] |
| FLORES+ devtest (`FLO`) | `openlanguagedata/flores_plus` (gated), devtest, `eng_Latn` and `spa_Latn` | 1012 sentences per direction (en→es, es→en) [decided] | 0 | yes [decided] | 128; output cut at the first newline, after leading whitespace is stripped (DT7) [decided cut; DT7 proposed, OD-74] | corpus chrF++ (sacrebleu `CHRF(word_order=2)`), signature reported [decided] | prompt wording under the chat template [proposed: spec-writer, OD-20] |
| IFEval / IFEval_es (`IFE`) | `google/IFEval` train / `BSC-LT/IFEval_es` test | 541 | 0 | yes [proposed: spec-writer, OD-21] | 1280 [proposed: the lm-eval 0.4.13 default, `decisions/04` §2; not in the list confirmed in §8; OD-21] | prompt-level strict accuracy [decided] | run only on block models and AR models [decided: Ciro, 2026-11-02, decision A(c)]; not fully parallel (see §17) |

- **Task types per language** (issue #14 asks for at least two): four for the block and AR models (math word problems with CoT, MGSM; knowledge multiple choice with CoT, MMLU-ProX-Lite; translation, FLORES+; instruction following, IFEval), three for LLaDA and Dream (no IFEval).
- **Language of the condition:** instruction, item and expected answer are in the native language of each condition (`mgsm_native_cot_es`, IFEval_es, MMLU-ProX es). For FLORES the condition is the output language: en→es gives Spanish output, es→en gives English output, so the input language flips with it [decided: Ciro, 2026-11-01, `decisions/01` §3].
- **Prompts:** lm-eval 0.4.13's exact rendered prompts when scoring goes through the "replay" model [decided: Ciro, 2026-11-02, `decisions/02` §4; to be tested on CPU first, with the re-implementation fallback].
- **Every output is cut at the first end-of-text token before scoring, the same way for dLLM and AR** [decided, `decisions/02` §1.1].
- **Pilot split:** 50 items per benchmark and language [decided: the 50-item pilot, `decisions/02` §3]. These items are held out from the main analysis [decided: Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 1); OD-10], so the main-analysis n is n − 50. Every SDE is given at n − 50 and at n.
- **Subsamples:** Q2.9 uses a fixed 100-item subsample per language for LLaDA and Dream [decided]. It is drawn with a fixed seed from the non-pilot MGSM items, with the same item ids in es and en [proposed: spec-writer, OD-22]. No other subsample is decided. The MMLU-ProX 300-item subsample for full-canvas models is a [proposed] cut option only (`decisions/04` §3 B; `open-decisions.md` §3).
- **Dataset revisions:** §8.

### 2.3 Languages

Spanish (`es`) and English (`en`) for every cell, on parallel items. MGSM and MMLU-ProX-Lite match item by item [reported by agent, unverified: `decisions/04` §4, "es/en match on ids, category and answer for all 588 items"]. IFEval_es matches at prompt level only (§17). FLORES sentences are parallel by sentence id.

### 2.4 Batch size

- All quality runs (E2 quality, E3a, E3b, pilot) decode at batch 1. The harness decodes one prompt at a time: `decode()` raises if `prompt_ids` is not 1-D [sourced: `src/dllm_planners/decoding/loop.py:253-260`].
- Q2.3 timing and Q2.9 run at batch 1; Q2.9 adds one largest-batch point for the block and AR models [decided, `decisions/04` §7].
- Q2.4 sweeps the batch from 1 until out-of-memory for three dLLM–AR pairs (Fast-dLLM v2 with sub-block cache on and off; LLaDA; Dream), each against its AR partner. Static batches; output forced to the same fixed length for AR and dLLM (for Dream, the canvas); one prompt-length bucket per batch [decided: Ciro, 2026-11-02; Dream added by Ciro, 2026-11-02 (`reviews/2026-11-02-spec-claude-review.md` §1, D1)]. Batch values: powers of two, 1, 2, 4, ... until the first OOM [proposed: spec-writer, OD-23].

### 2.5 Planners per model

Applicability [decided: Ciro, 2026-11-01, `decisions/01` §5; Nemotron as Fast-dLLM v2: agent's call]:

| Planner (count rule × grouping rule, or published name) | Fast-dLLM v2 / Nemotron (block) | LLaDA (pure diffusion) | Dream (full canvas) | Tier | In harness at the frozen commit |
|---|---|---|---|---|---|
| Model default | `threshold` 0.9 × `co-reveal` | low-confidence `top-k-schedule` × `co-reveal` | entropy `top-k-schedule-dream` × `co-reveal` | 1 | yes |
| `top-k` × `co-reveal`, k ∈ {1, 2, 4, 8} | yes | yes | yes | 1 | yes; the bench `topk` rate kind is missing for block models [sourced: `bench/spec.py:51-55` has only `threshold`, `steps_fraction`, `autoregressive`] |
| `top-k`, random order | yes | yes | yes | 2 | no |
| Fast-dLLM `threshold` τ | yes | no under pure diffusion (Jazbec et al. 2512.09106, Table 4, BL = 256, GSM8K: the threshold peaks at 38.7% at NFE 32.1; Random reaches 39.8% at NFE 32 and 51.6% at NFE 256 [sourced, read in the PDF]; `decisions/03` §4 called this a collapse) | needs a confidence order | 1 | yes |
| Fast-dLLM `factor` | yes | yes | yes | 1 | no |
| EB-Sampler | yes | yes | yes | 1 | no |
| PARD (published-only; leftmost accepted prefix under a threshold, 2607.24306 §3) | yes | no | no | 1 in E3a-2, 2 in E3b | no |
| DUS | unknown with sub-block 8 | yes | yes | 1 in E3a-2, 2 in E3b | no |
| `one-per-word`, `word-serial`, `word-gated`, `random-paced` | yes | yes | yes | 1 / 2 | no |
| no-adjacent-pair, shifted-boundary placebo (grouping controls; names not yet agreed, OD-30) | yes | yes | yes | 1 | no |
| SetCommit (selection only) | unknown | yes | yes | 2 | no |
| LSP | unknown | yes | yes | 3 | no |
| Learn2PD | no | public checkpoint | no | 3 | no |
| CoDR, ReMDM (remasking) | conflicts with prefix cache | yes | yes | backlog | no |

- At the frozen commit the only grouping rule is `CoReveal` [sourced: `decoding/planners/grouping.py:10`], and the count rules are `TopK`, `ScheduledTopK`, `DreamScheduledTopK` and `Threshold` [sourced: `decoding/planners/count.py:16, 38, 149, 204`].
- **Naming (OD-81; `results-schema.md` names).** A planner is a count rule × a grouping rule (ADR-0001). The ordering score (confidence, low-confidence, entropy, random) is a third axis with its own column (`planner_ordering_score`); it is listed per model in §2.1, and `top-k, random order` changes only the ordering. **Clash with ADR-0001, written here and not resolved (no ADR now; OD-81; the ordering axis is OD-82):** ADR-0001's `top-k` row describes the LLaDA schedule (k = L/N), while the code's `TopK` is a fixed k per step (`count.py:16`). The harness names `top-k-schedule` and `top-k-schedule-dream` are the LLaDA and Dream step schedules (`count.py:58`, `count.py:164`). The results schema's `planner_count_rule` uses `top-k` for the fixed k (AR rows are `top-k` with k = 1), the harness names for the schedules, and `published-only` for published planners whose count rule is not mapped. DUS, SetCommit and PARD are `published-only` until their grouping family is checked (OD-45): DUS is a count rule with a dilated-spacing post-filter (2506.19037); PARD is a threshold on a contiguous left prefix (2607.24306 §3); SetCommit is a coordinated set selection (2610.31120 §3.2).
- Excluded: planners that need training (dSpark, D2F, UPO, dUltra, TIPS, ADJUST, CoDD; the Jazbec et al. policy only if checkpoints exist), extra forward passes (RPS, LookUM, DARD, APD), model-specific (OBA, PACE), theory only, and early exit (Prophet, C⁴) [decided, `decisions/01` §5].
- The two grouping controls and the definition of `random-paced` at fixed k are not ADR-0001 names or definitions. Proposed definitions are in §6.0; naming them may need an ADR, which only a human creates (OD-30, OD-31).

### 2.6 Metric definitions

All metrics are computed on the output after the cut at the first end-of-text token (FLORES: also cut at the first newline).

**Word** [proposed: spec-writer, OD-24]: a maximal run of Unicode letters, `\p{L}+`, in the cut output. Digit runs and punctuation are not words. The same definition is used in both languages and for every model, so it does not depend on any tokenizer. "Multi-token word": a word whose characters are covered by two or more output tokens of the model that produced it.

**Task quality** [decided, `decisions/02` §1.1; lm-eval v0.4.13 task definitions reused on our generations]:

| Benchmark | Primary (unit) | Secondary |
|---|---|---|
| MGSM | exact match with `flexible-extract`, last number (0/1 per item) | `strict-match` ("La respuesta es N" / "The answer is N"); extraction-failure rate per language |
| MMLU-ProX-Lite | accuracy with the lm-eval regex (0/1) | accuracy with a case-insensitive regex symmetric across languages; extraction-miss rate per language |
| IFEval / IFEval_es | prompt-level strict accuracy (0/1 per prompt) | instruction-level strict (pooled ratio over instructions); prompt- and instruction-level loose; es-en contrast with and without `language:*` and `length_constraints:*` instructions; `langdetect` seeded |
| FLORES+ | corpus chrF++ (points, 0-100), sacrebleu `CHRF(word_order=2)`, signature reported | — |

**Language and form** [decided, `decisions/02` §1.2]:
- **Language fidelity:** Language Confusion Benchmark line-level pass rate: fastText `lid.176`, lines of at least 5 words, score threshold 0.3 (below it the line is "unknown" and fails). Numbers, operators and LaTeX are stripped first. Reported per response (pass = every eligible line passes) and per line (%).
- **Broken-word rate:** broken words per 100 scored words (unit: words per 100 words), over all scored words and over multi-token words, per language. Subtypes:
  - *non-word:* multi-token, absent from Hunspell (union of `es_*` / `en_US` + `en_GB`), wordfreq Zipf below τ_Z, and not in the other language's lexicon (words in the other language's lexicon count as "foreign", not broken); "truncation" is a sub-label;
  - *splice:* the prefix of one in-lexicon word joins the continuation of another word that appears whole in the same output, split at a token boundary (adapted from 2610.16516 §4.6);
  - *duplicate:* a word equal to the previous one, excluding a per-language allowlist.
  - τ_Z is tuned on a development split and frozen; τ_Z ∈ {1.5, 2.0} is reported as sensitivity. The rate feeds a decision only if it passes the validation gate (§11.3).
  - Rate of a cell = 100 × Σ broken / Σ scored words over the cell's items (pooled ratio) [proposed: spec-writer, OD-25]; the mean of per-item rates is a sensitivity analysis.
- **Grammar (secondary, not optional):** LanguageTool GRAMMAR + CONFUSED_WORDS matches per 100 words; within-language deltas only [decided: Ciro, 2026-11-02]. ParallelBench's binary grammar score is a decided secondary metric (`decisions/02` §1.2; results-schema column 160, `grammar_binary_ok`; the Spanish rule set is OD-87).
- **Length and truncation:** output words per item, output tokens per item (content and raw), truncation rate, parse/extraction-failure rate. Two warning flags, neither changes a label: the truncation-imbalance flag at 5 pp (DT5) and the MMLU-ProX extraction-asymmetry flag at 5 points (DT6) [decided: Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 15); OD-73; `preregistration.md`, design threats].

**Cost and speed** [decided, `decisions/02` §1.3]:

| Metric | Definition | Unit |
|---|---|---|
| NFE per item | forward passes counted in the decode loop, total and by role (prefill, decode, commit) | forwards |
| Tokens per forward (TPF) | committed tokens / forwards. *Content:* tokens before the first stop / forwards up to the forward that committed the last of them [proposed: spec-writer operationalization, OD-26]. *Raw:* all committed tokens / all forwards | tokens per forward |
| Forwards per output word | NFE / output words | forwards per word |
| Tokens per word (fertility), canonical | the output text re-tokenized with one rule for every model (the model's own tokenizer, no chat template); words = letter runs (`\p{L}+`); the gap to the generated tokens before the first stop is a diagnostic [decided: Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 13); OD-89] | tokens per word |
| FLOPs per output token / per word | analytic per-forward formula (linear + attention + LM head) from logged `q_tokens`, `n_ctx`, `n_logit_pos` and each model's `config.json`, summed over forwards | FLOP per token, FLOP per word |
| Arithmetic intensity | FLOPs / bytes moved per forward, against the L4 ridge (about 403 FLOP/B dense) [hypothesis: 121 TFLOPS dense bf16 / 300 GB/s, from the NVIDIA L4 page as reported by the metrics note, agent, unverified] | FLOP/B |
| Throughput | system level: B × generated tokens / wall time; plus output words / s | tokens/s, words/s |
| Latency per item | seconds per item (p50, p95), seconds per output word; prefill/decode split for AR and block models; "not applicable" for full-canvas models, which show total time [decided, `decisions/04` §7] | s, s per word |
| Peak memory and OOM batch | `torch.cuda.max_memory_allocated`, `max_memory_reserved`, one `nvidia-smi` snapshot; largest batch before OOM | GiB, batch size |
| GPU-kernel share (Q2.6) | Σ kernel durations from the `torch.profiler` Chrome trace / wall time | fraction |
| Energy | out of scope [decided: Ciro, 2026-11-02] | — |

**Per-word normalization.** Speed and cost are reported per item and per output word (and FLOPs per word). Issue #14 asks for per-word measures because Spanish uses more tokens per word [hypothesis in issue #14]. dLLM vs AR is also compared per token, the unit the papers use; that assumes similar tokenizations within a pair, and Q0.1 checks it [decided: Ciro, 2026-11-02, Q0.2 caveat].

### 2.7 Statistical plan

[decided: Ciro, 2026-11-02, `decisions/02` §3, unless marked]
- **Resampling unit:** the item. For es-en contrasts the unit is the parallel item (the es and en versions with the same id are resampled together). FLORES: the sentence id, resampled jointly for both directions.
- **Paired bootstrap over items:** 10,000 resamples, percentile 95% CI. Bootstrap seed 0 [proposed: spec-writer].
- **Corpus-level metrics are recomputed on every resample:** chrF++ from summed per-sentence sufficient statistics; IFEval instruction-level as a pooled ratio; broken-word and grammar rates as pooled ratios [proposed for the rates, OD-25]. For dLLM vs AR within one FLORES direction, sacrebleu `--paired-bs` is also reported as a cross-check.
- **Dream's two seeds:** the item's score is the mean over its two seeds before any contrast; seeds are not resampled [proposed: spec-writer, OD-15].
- **One primary outcome per question; Holm correction over model × benchmark** within each question's family (each question's family is listed in §3-§6). Holm needs p-values: the two-sided percentile-bootstrap p-value, p = 2 × min(share of resamples ≤ 0, share ≥ 0) [proposed: spec-writer, OD-28].
- **Outcome labels** [decided: Ciro, 2026-11-02 (`reviews/2026-11-02-spec-claude-review.md` §1, D2); the rules, the precedence table and the open-interval margins are in `preregistration.md` §2.2]:
  - **Yes:** the Holm-adjusted test rejects 0 in the stated direction (labels per `preregistration.md` §2.2).
  - **No:** the CI90 lies inside the open interval (−δ, +δ) (equivalence) [decided]. "No (effect below δ)" if a Yes or a Reverse also holds; its significance is reported.
  - **Reverse:** the CI excludes 0 in the other direction [decided].
  - **Inconclusive:** anything else.
  - Holm-adjusted equivalence (Holm-TOST) is a sensitivity analysis only, labelled "No (Holm-TOST sensitivity)". The planning verdict "cannot decide at this n" is printed beside the observed label and never changes it.
- **Margins δ (smallest effect that matters)** [decided: Ciro, 2026-11-02]: 5 pp accuracy; 2 chrF++; 1 broken word per 100 words; 10% on forward-pass and time ratios. A 10% ratio margin is applied on the log scale: δ_log = log 1.10 = 0.0953. The boundary convention is stated once, in `preregistration.md` §1.

### 2.8 Smallest detectable effect (SDE)

**Definition** [proposed: spec-writer, OD-29]. For a paired contrast with per-item standard deviation SD and n items, SDE = (z₁₋α/(2m) + z₀.₈₀) × SD / √n, two-sided α = 0.05, power 0.80, with m the size of the question's Holm family (worst case, the first Holm step). I report it unadjusted (m = 1) and Holm-adjusted; the verdict uses the Holm-adjusted value as a planning label only; the observed labels are in `preregistration.md` §2.2 (`reviews/2026-11-02-spec-claude-review.md` §1, D2). z₀.₉₇₅ = 1.960, z₀.₈₀ = 0.842 (computed with Python `statistics.NormalDist`).

**Verdict rule** (Juan's wording, issue #14): if the SDE exceeds δ, the experiment cannot decide that question at that n. A range is given because the variance is assumed: "can decide" if the upper end ≤ δ; "cannot decide at this n" if the lower end > δ; "depends on the variance, the pilot decides" otherwise. A second, narrower reading (whether a true zero effect would reach "No" with 80% power: margin ≥ (z₁₋₀.₀₅/m + z₀.₉₀) × SE) is reported in `preregistration.md` §4 and is [proposed].

**Variance assumptions (all [hypothesis], none measured).** Ranges for binary scores follow the arithmetic of the agent reviewer in `drafts/review-e0-e2-v1.md` (history, not a decision); the others are mine.

| Contrast type | Assumed per-item SD of the contrast |
|---|---|
| es-en difference-in-differences (DiD) of a 0/1 score (Q2.1, Q2.8, Q3a.1) | √(2 p_d (1 − ρ)), p_d = 0.15-0.30 (share of items where the two cells disagree, per language), ρ = 0.3-0.5 (correlation of the es and en deltas): 0.387-0.648 |
| DiD of sentence chrF++ (FLORES) | 8-15 chrF++ points |
| Within-language difference of two cells, 0/1 score (Q3a.4, Q3a.5) | √p_d, p_d = 0.10-0.25: 0.316-0.500 |
| Within-language guard difference, 0/1 (Q3b.1) | √p_d, p_d = 0.05-0.15: 0.224-0.387; FLORES 3-6 chrF++ |
| Within-language planner difference, chrF++ (Q3a.4, Q3a.5) | 4-8 chrF++ |
| log ratio of forwards per item, es vs en (Q2.2) | 0.2-0.4 |
| es-en difference of log time ratios (Q2.3) | 0.3-0.6 |
| Q2.9 interaction of log time ratios | 0.2-0.5 |
| Broken words per 100 words, DiD (Q3a.2) | 3-6 (MGSM, IFEval); 5-10 (FLORES, short outputs) |
| Broken words per 100 words, within-language arm difference (Q3b.1, Q3b.2) | 2-4 (MGSM, IFEval); 4-8 (FLORES) |
| Broken words, cross-language DiD of arm differences (Q3b.3) | √(2(1 − ρ)) × the above, ρ = 0.3-0.5: 2.0-4.7 (MGSM, IFEval); 4.0-9.5 (FLORES). Sensitivity ρ = 0: √2 × the above: 2.8-5.7; 5.7-11.3 |

**Provisional SDE before the pilot.** n − 50 applies if the pilot is held out (OD-10). Calculations: `python -c` with `statistics.NormalDist`, run 2026-11-02 in this session; the formula is above.

| Question | Benchmark | n (n − 50) | m (Holm) | SDE unadjusted | SDE Holm | δ | Verdict at n (at n − 50) |
|---|---|---|---|---|---|---|---|
| Q2.1 | MMLU-ProX | 588 (538) | 6 | 4.5-7.5 pp (4.7-7.8) | 5.6-9.3 pp (5.8-9.7) | 5 pp | **cannot decide at this n** (same at n − 50) |
| Q2.1 | FLORES | 1012 (962) | 6 | 0.70-1.32 (0.72-1.35) | 0.88-1.64 (0.90-1.68) | 2 chrF++ | can decide (same) |
| Q2.1 (descriptive) | MGSM | 250 (200) | — | 6.9-11.5 pp (7.7-12.8) | — | 5 pp | cannot decide (descriptive anyway) |
| Q2.1 (descriptive) | IFEval | 541 (491) | — | 4.7-7.8 pp (4.9-8.2) | — | 5 pp | depends (descriptive anyway) |
| Q2.8 (main, ρ = 0.3-0.5) | MMLU-ProX | 588 (538) | 2 | 4.5-7.5 pp | 4.9-8.2 pp (5.1-8.6) | 5 pp | depends (cannot at n − 50) |
| Q2.8 (sensitivity, ρ = 0) | MMLU-ProX | 588 | 2 | 6.3-9.0 pp | 7.0-9.9 pp | 5 pp | cannot decide at this n |
| Q2.8 | FLORES | 1012 (962) | 2 | 0.70-1.32 | 0.78-1.45 (0.80-1.49) | 2 chrF++ | can decide |
| Q2.2 | MGSM | 250 (200) | 2 | 3.6-7.3% (4.0-8.2%) | 4.0-8.1% (4.5-9.1%) | 10% | can decide (same) |
| Q2.3 | MGSM, block and AR pairs | 250 (200) | 6 | 5.5-11.2% (6.1-12.6%) | 6.8-14.1% (7.7-15.9%) | 10% | depends (same) |
| Q2.3 | MGSM, LLaDA and Dream pairs, all items | 250 (200) | 6 | 5.5-11.2% | 6.8-14.1% | 10% | depends |
| Q2.3 | FLORES, all sentences | 1012 (962) | 6 | — | 3.3-6.8% (3.4-7.0%) | 10% | can decide |
| Q2.3 | any benchmark on a 100-item subsample | 100 | 6 | 8.8-18.3% | 11.0-23.2% | 10% | cannot decide at this n |
| Q2.3 part (i), per language (own family m = 12; OD-68) | MGSM / FLORES | 250 / 1012 | 12 | — | 7.3-15.1% / 3.6-7.2% | 10% | depends / can decide |
| Q2.4 | throughput ratio per batch size (10 measured batches per side, CV 2-5% [hypothesis]) | 10 + 10 | — | 2.7-6.9% (t, 18 df) | — | 10% | can decide per batch size |
| Q2.9 | MGSM, LLaDA / Llama-3 | 100 | 1 | 5.8-15.0% | — | 10% | depends |
| Q2.9 (secondary) | MGSM, Fast-dLLM v2 / Qwen2.5 | 250 (200) | — | 3.6-9.3% (4.0-10.4%) | — | 10% | can decide (depends at n − 50) |
| Q3a.1 | MGSM | 250 (200) | 5 | 6.9-11.5 pp (7.7-12.8) | 8.4-14.0 pp (9.4-15.7) | 5 pp | **cannot decide at this n** (same) |
| Q3a.1 | FLORES | 1012 (962) | 5 | 0.70-1.32 | 0.86-1.61 (0.88-1.65) | 2 chrF++ | can decide |
| Q3a.1 | IFEval (block) | 541 (491) | 5 | 4.7-7.8 pp | 5.7-9.5 pp (6.0-10.0) | 5 pp | **cannot decide at this n** |
| Q3a.2 | MGSM | 250 (200) | 5 | 0.53-1.06 | 0.65-1.30 (0.72-1.45) | 1 per 100 words | depends |
| Q3a.2 | IFEval (block) | 541 (491) | 5 | 0.36-0.72 | 0.44-0.88 (0.46-0.93) | 1 | can decide |
| Q3a.2 | FLORES | 1012 (962) | 5 | 0.44-0.88 | 0.54-1.07 (0.55-1.10) | 1 | depends (narrowly) |
| Q3a.4 | MGSM | 250 (200) | 5 | 5.6-8.9 pp | 6.8-10.8 pp (7.6-12.1) | 5 pp | **cannot decide at this n** |
| Q3a.4 | FLORES | 1012 (962) | 5 | 0.35-0.70 | 0.43-0.86 (0.44-0.88) | 2 chrF++ | can decide |
| Q3a.4 | IFEval (block) | 541 (491) | 5 | 3.8-6.0 pp | 4.6-7.3 pp (4.9-7.7) | 5 pp | depends |
| Q3a.5 | MGSM | 250 (200) | 1 | 5.6-8.9 pp (6.3-9.9) | — | 5 pp | **cannot decide at this n** |
| Q3a.5 | FLORES | 1012 (962) | 1 | 0.35-0.70 (0.36-0.72) | — | 2 chrF++ | can decide |
| Q3b.1 (broken words) | MGSM | 250 (200) | 4 | 0.35-0.71 | 0.42-0.84 (0.47-0.94) | 1 | can decide |
| Q3b.1 (broken words) | IFEval (block) | 541 (491) | 4 | 0.24-0.48 | 0.29-0.57 (0.30-0.60) | 1 | can decide |
| Q3b.1 (broken words) | FLORES (LLaDA) | 1012 (962) | 4 | 0.35-0.70 | 0.42-0.84 (0.43-0.86) | 1 | can decide |
| Q3b.1 (guard, one-sided reach, unadjusted; OD-52) | MGSM / IFEval / FLORES | 250 / 541 / 1012 | 1 | 3.5-6.1 pp / 2.4-4.1 pp / 0.23-0.47 | — | 5 pp / 5 pp / 2 | depends / can / can |
| Q3b.2 | MGSM / IFEval / FLORES | 250 / 541 / 1012 | 8 | 0.35-0.71 / 0.24-0.48 / 0.35-0.70 | 0.45-0.90 / 0.31-0.61 / 0.45-0.90 | 1 | can decide |
| Q3b.3 (tier 2) | MGSM / IFEval / FLORES | 250 / 541 / 1012 | 4 | 0.35-0.84 / 0.24-0.57 / 0.35-0.83 | 0.42-1.00 / 0.29-0.68 / 0.42-0.99 | 1 | can decide at ρ = 0.3-0.5 (main; MGSM at the edge); depends at ρ = 0 (sensitivity) |
| Q3a.1 if k = 1 runs on a 100-item subsample (cut option) | MGSM / FLORES / IFEval | 100 | 5 | 10.8-18.2 pp / 2.2-4.2 / 10.8-18.2 pp | 13.2-22.2 pp / 2.7-5.1 / 13.2-22.2 pp | 5 pp / 2 / 5 pp | cannot decide at this n |
| Q3a.2 if k = 1 on 100 items (cut option) | MGSM, IFEval / FLORES | 100 | 5 | 0.84-1.68 / 1.40-2.80 | 1.03-2.05 / 1.71-3.42 | 1 | cannot decide at this n |
| Q2.1 if MMLU-ProX is subsampled to 300 for LLaDA and Dream (cut option) | MMLU-ProX | 300 | 6 | 6.3-10.5 pp | 7.8-13.0 pp | 5 pp | cannot decide at this n |

**Reading.** Under these assumptions, MGSM cannot decide any accuracy contrast (Q3a.1, Q3a.4, Q3a.5) and MMLU-ProX cannot decide Q2.1 with Holm over six tests. FLORES can decide every chrF++ contrast. Broken words per 100 words can decide the E3b contrasts and part of Q3a.2. These are provisional [hypothesis]; the pilot recomputes them.

**Recomputation rule** [proposed: spec-writer, OD-29]: after the pilot, the SDE is recomputed with the same formula and the same m, by the rule in `preregistration.md` §4 (recomputation) and §4.2 (variance source per question). This spec does not restate the steps. The planning label "cannot decide at this n" never overrides an observed label (`reviews/2026-11-02-spec-claude-review.md` §1, D2; `preregistration.md` §2.2). δ and every gate threshold are never changed after pilot data (`reviews/2026-11-02-spec-claude-review.md` §1, D5).

---

## 3. E0. Tokenization

### Q0.1 [decided: Ciro, 2026-11-01] (descriptive)

- **Question.** For each tokenizer used by our models (Qwen2.5 as used by Fast-dLLM v2 7B, Dream-v0-Instruct-7B and Qwen2.5-7B-Instruct; LLaDA-8B-Instruct; Llama-3-8B-Instruct; Nemotron-Labs-Diffusion-8B), what percentage of Spanish and of English words is encoded as two or more tokens, and how many tokens per word, on (a) the FLORES+ devtest references (1012 sentences per language) and (b) the AR models' outputs on each benchmark (`QW-ar`, `LM-ar`, `NM-ar`)?
- **Why.** It replaces the cited "49.1% vs 5.4%" figure (reported by a project document, `vault/50-maps/open-questions.md` "Datos a re-medir", not measured by us) with our own measurement. It is also the check behind per-token dLLM-AR comparisons (Q0.2 caveat, §2.6).
- **Cells.** CPU only; no decoding. FLORES references need the gated FLORES+ access (human step). AR outputs exist only after the E2 AR runs, so part (b) runs after them.
- **Method** [proposed: spec-writer, OD-24]. Word = `\p{L}+` (§2.6). Each text is tokenized whole (no special tokens, no chat template); token-to-word assignment by character offsets for fast tokenizers; Dream has no fast tokenizer [reported by the vault note `vault/50-maps/open-questions.md`, "Estrategia de frontera de palabra"; not checked by us], so Dream is measured with the Qwen2.5 fast tokenizer only if a CPU check shows identical ids on all FLORES references; otherwise through `WordMap.from_token_ids` (reported by the readiness audit §2, agent, unverified).
- **Metrics.** Per tokenizer × language × text source: tokens per word (total tokens / total words, and the mean per word), % of words with ≥ 2 tokens, es/en ratio of each.
- **Statistics.** Descriptive; bootstrap 95% CI over sentences or items.
- **SDE.** Not applicable (no decision rule).
- **Plan consequence.** The decided rule: unless Q0.1 shows a large fertility difference within a pair, per-token comparison stands; if it does, that pair's per-token comparisons are flagged and its per-word comparisons are primary [decided: Ciro, 2026-11-02]. "Large" is not defined; default threshold: tokens per word differ by more than 10% within the pair in either language [proposed: spec-writer, OD-32]. The Qwen-derived pairs are expected to pass and LLaDA vs Llama-3 is the pair at risk [hypothesis]. Values for LLaDA on Spanish and English FLORES references: 1.771 (es) and 1.073 (en) tokens per word are **reported, not re-measured**, by `ref-main-idea` §2.2, Table 1 (FLORES-200 devtest; alphabetic words; tokens mapped to words by character offsets; source: `vault/10-research/concepts/fertility.md`, "Mediciones citadas"). `decisions/04` §2 gave planning estimates of 1.92 (es) and 1.26 (en) from the tokenizer files, made with another method [planning]. The two sets disagree (OD-90); Q0.1 re-measures both with the project pipeline. Qwen's 1.61 (es) is a planning estimate from `decisions/04` §2 [planning].
- **Shell:** T0.1.

Q0.2 (token-id identity) is removed as an experiment and kept as the stated caveat above; Q0.3 is removed [decided: Ciro, 2026-11-01/02].

---

## 4. E2. dLLM vs AR: quality, speed and cost, es vs en

**Shared E2 cells (quality, all at batch 1, trace mode):**

| Model cell | MGSM-0 | MMLU | FLO | IFE |
|---|---|---|---|---|
| `V2-t0.9` | yes | yes | yes | yes |
| `LL-k2`, `LL-k4` | yes (EOS suppression on) | yes (suppression off) | yes (suppression per pilot) | no |
| `DR-k2`, `DR-k4` (2 seeds) | yes | yes | yes | no |
| `QW-ar` (per pair route) | yes | yes | yes | yes |
| `LM-ar` | yes | yes | yes | yes (descriptive only; LLaDA has no IFEval) |
| `NM-t0.9`, `NM-ar` (gated) | yes | yes | yes | yes |
| `LL-b32-t0.9` (optional) | yes | yes | yes | no |

No reference-cell (one-token-per-step) runs in E2 [decided: Ciro, 2026-11-02]. The k = 1 cells of E3a are never shown in E2's tables or figures [decided: Ciro, 2026-11-02, spec session].

### Q2.1 [decided: Ciro, 2026-11-01]

- **Question.** On MMLU-ProX-Lite (0-shot chain-of-thought, accuracy) and FLORES+ devtest (corpus chrF++), with each dLLM at its primary point (Fast-dLLM v2 τ = 0.9; LLaDA 2 tokens per step; Dream 2 tokens per step) and its AR partner greedy (Qwen2.5-7B-Instruct for Fast-dLLM v2 and Dream; Llama-3-8B-Instruct for LLaDA), is the score difference dLLM − AR more negative in Spanish than in English?
- **Contrast.** Per item, D = (dLLM − AR)_es − (dLLM − AR)_en. FLORES: D = [chrF++(dLLM, en→es) − chrF++(AR, en→es)] − [chrF++(dLLM, es→en) − chrF++(AR, es→en)], corpus-level on each resample of sentence ids. The second measurement at the reference cell is dropped [decided: Ciro, 2026-11-02].
- **Cells.** `V2-t0.9` vs `QW-ar@v2`; `LL-k2` vs `LM-ar`; `DR-k2` (2 seeds, averaged per item) vs `QW-ar@dream`. MMLU (588 per language, cap 512, 0-shot CoT, chat template), FLO (1012 per direction, cap 128, 0-shot, chat template, newline cut). Batch 1. The k = 4 points of LLaDA and Dream run for the curves (F2.1), not for the rule.
- **Planners.** Each model's default count rule at its primary point, `co-reveal`; AR `top-k` k = 1.
- **Metrics.** Primary: MMLU-ProX accuracy (lm-eval regex); FLORES corpus chrF++. Descriptive only [decided]: MGSM and IFEval (same contrast form), language fidelity, broken words per 100 words, grammar matches per 100 words (within language), output words per item, truncation rate.
- **Statistics.** Paired bootstrap over items; Holm over pair × benchmark, m = 6 (3 pairs × 2 primary benchmarks); δ = 5 pp (MMLU-ProX), 2 chrF++ (FLORES).
- **SDE.** MMLU-ProX: 5.6-9.3 pp with Holm, so **cannot decide at n = 588** under the assumed variance; FLORES: 0.88-1.64 chrF++, can decide (§2.8).
- **Gate for E3** [proposed, OD-33 for the values; decided: point estimates and no MMLU-ProX clause, Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 4)]: a dLLM whose Spanish score at its primary point, on the main-run items, is below half of its AR partner's Spanish score on that benchmark does not go on to E3 for that benchmark. Point estimates decide, not CIs. The gate is checked on MGSM, FLORES and IFEval (the E3 benchmarks) from the E2 runs; MMLU-ProX does not enter it, so its chance clause is removed.
- **What changes in the plan.**
  - *Yes:* a Spanish-specific penalty of the dLLM at its usual setting; E3a/E3b keep their Spanish motivation; Q3a.1 then asks whether parallelism explains it.
  - *No:* the dLLM-AR gap does not depend on language at the operating point; E3's Spanish motivation rests on Q3a.1 and Q3a.2 alone.
  - *Reverse:* the dLLM loses less in Spanish; reported; no run is dropped.
  - *Inconclusive or cannot decide:* reported with its SDE; no run is dropped.
  - *Gate fails:* that model leaves E3 for that benchmark [agent's call, `decisions/01` §6].
- **Shells:** T2.1, F2.1.

### Q2.2 [decided: Ciro, 2026-11-01; scope decided 2026-11-02]

- **Question.** On the same MGSM problems (250 per language, 0-shot, cap 512), does a threshold dLLM (Fast-dLLM v2 at τ = 0.9; Nemotron at τ = 0.9 if its gate passes) need more forward passes per problem in Spanish than in English?
- **Scope.** Only the threshold models enter the decision rule [decided: Ciro, 2026-11-02]. LLaDA and Dream run every step, so their forwards per item are cap / k in both languages and the answer would be "no" by construction [reported by agent, partly checked: the harness uses `early_exit=False` for LLaDA and Dream, `runs/profiles.py:315, 329`, read by me; the official samplers' behavior is reported by agent, unverified]. For LLaDA and Dream, forwards per output word, es vs en, is reported as descriptive only. `LL-b32-t0.9`, if run, is descriptive too.
- **Cells.** `V2-t0.9`, `NM-t0.9`; MGSM-0; batch 1; trace mode.
- **Metrics.** Primary: per item, log(NFE_es) − log(NFE_en), with NFE the total forwards counted in the loop (prefill, decode and commit) [proposed: total NFE, OD-26]. Also reported: the decomposition of the es/en ratio of forwards per item into output words per item × tokens per word × forwards per token (F2.5).
- **Secondary, no decision value (DT2):** the es − en contrast of log(1 / content TPF), with its CI, beside the primary. It is not co-primary: the decided primary is forwards per problem (`decisions/01` Q2.2) [proposed, OD-71; `preregistration.md`, Q2.2].
- **Statistics.** Paired bootstrap over items; Holm over models, m = 2; δ = 10% (δ_log = 0.0953, §2.7).
- **SDE.** 4.0-8.1% with Holm at n = 250 (4.5-9.1% at n = 200): can decide.
- **What changes in the plan.**
  - *Yes:* the "double multilingual tax" reported by Fayyaz et al. (2610.25835) holds with English as a measured condition; Spanish costs more forwards at equal τ; E3a-2's cost axis must be per word, as decided.
  - *No:* at τ = 0.9 the threshold rule costs the same forwards in both languages; per-item cost differences come only from length.
  - *Reverse:* Spanish needs fewer forwards; reported.
  - No run is made unnecessary by Q2.2.
- **Why** [decided text, erratum 2026-11-02]: it tests Fayyaz et al.'s double multilingual tax with English measured. In their 25-language run English is only the source language, so it has no measured cost (2610.25835, Fig. D.1 caption); they do generate English elsewhere, for example German-to-English on WMT23 (§2) [sourced, read in the PDF]. Spanish is among their 25 languages (Table D.1).
- **Shell:** F2.5.

### Q2.3 [decided: Ciro, 2026-11-01]

- **Question.** At batch 1 on the L4, does each dLLM take less time per item than its AR partner, and is that speedup smaller in Spanish than in English?
- **Pairs.** Fast-dLLM v2 vs Qwen2.5-7B, LLaDA vs Llama-3-8B, Dream vs Qwen2.5-7B (batch 1 here; Dream's batch sweep is Q2.4; the earlier "batch 1 only" text was corrected on 2026-11-02, `reviews/2026-11-02-spec-claude-review.md` §1, D1), and Nemotron diffusion vs AR mode if its gate passes [decided: Ciro, 2026-11-02].
- **Cells.** Every speed point of each dLLM (`V2-t0.9`; `LL-k2`, `LL-k4`; `DR-k2`, `DR-k4`; `NM-t0.9`) and each AR through HF `generate` (primary) and through our loop (check), timing mode, batch 1, the same prompts and caps as the quality cells. The Fast-dLLM v2 primary timing point is `V2-t0.9`, with sub-block cache off [proposed; OD-76]; `V2-t0.9-sbc` is timed in Q2.4 and reported descriptively here. Reason: Fast-dLLM v2 finds the sub-block cache gives negligible gains at small batch and no accuracy effect [sourced: 2509.26328 §4.3 and Fig. 6a, read in the PDF]. Benchmarks for the decision rule [proposed: spec-writer, OD-34]: MGSM-0 (all 250 per language) and FLORES (all 1012 per direction). MMLU-ProX and IFEval are timed on fixed 100-item subsamples per language, descriptive, to give F2.1 its x-values. Dream is timed with seed 0 only [decided: Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 10); OD-34]. The argument is in the code: Dream's forwards per item are cap / k by design, because the step count depends only on the number of masked positions and the step, and there is no early exit (`decoding/planners/count.py:173-183`; `runs/profiles.py:329`). The sampled values change neither the input shapes nor the forward count. That one seed is enough for wall-clock time is a hypothesis [hypothesis: per-forward time does not depend on the sampled tokens; not measured]. If the pilot logs wall times for both seeds, compare their medians; this needs no extra run.
- **Metrics** [decided]: at every point, p50 and p95 seconds per item, seconds per output word, words/s, tokens/s, analytic FLOPs per output word, peak memory.
- **Primary outcome** [proposed: spec-writer, OD-35]: per item, the es-en difference of log(t_dLLM / t_AR) at the primary point; the Spanish-vs-English interaction stays primary (OD-35). **Part (i), per-language speed, is a decision with its own family** (OD-68): per language, θ = mean log(t_dLLM / t_AR), Yes side negative ("the dLLM is faster"), δ = log 1.10, labels as in `preregistration.md` §2.2 (Q2.3 part (i)).
- **Statistics.** Paired bootstrap over items; Holm over pair × benchmark for the primary, m = 6 (8 if Nemotron runs); part (i) has its own Holm family, m = 12 (16 with Nemotron); δ = 10% on the time ratio.
- **SDE.** FLORES (all sentences): 3.3-6.8% with Holm, can decide. MGSM (all items): 6.8-14.1%, depends. On a 100-item subsample: 11.0-23.2%, cannot decide. Part (i) (own family, m = 12; SD of the per-item log ratio 0.3-0.6, the Q2.3 assumption [hypothesis]): MGSM 7.3-15.1% (depends), FLORES 3.6-7.2% (can decide), per language.
- **Validity condition.** Speed results carry the Q2.6 label ("overhead-bound" or not).
- **Design threat DT1:** in the full-canvas pairs (LLaDA, Dream) the Q2.3 time is set by the cap and k; the es-en contrast then mostly follows the cap and k rather than language [hypothesis]. An adjusted G is reported beside G (`preregistration.md`, Q2.3; OD-72).
- **What changes in the plan.**
  - *Yes (speedup smaller in Spanish):* the dLLM's batch-1 advantage shrinks in Spanish; E3a-2 must report seconds per item next to forwards per word.
  - *No:* the batch-1 speed ratio does not depend on language.
  - *Reverse:* reported.
  - *The dLLM is not faster in either language:* the "batch-1 latency" selling point does not hold for that pair on the L4 in our harness; Q2.4's crossover is then at B = 1 by construction for that pair, and its sweep becomes descriptive [proposed: spec-writer].
- **Shells:** F2.1, F2.3, T2.2.

### Q2.4 [decided: Ciro, 2026-11-01, extended on his request; protocol decided 2026-11-02]

- **Question.** On the L4, from which batch size does the AR produce more output words per second than the dLLM, in Spanish and in English, for three dLLM–AR pairs?
  - Block diffusion: Fast-dLLM v2 7B at τ = 0.9, sub-block cache on and off (`V2-t0.9-sbc`, `V2-t0.9`), vs Qwen2.5-7B-Instruct.
  - Full canvas: LLaDA-8B-Instruct at its primary point (`LL-k2`) vs Llama-3-8B-Instruct. LLaDA is [agent's call] (the most-cited dLLM in the papers folder: 73 of 84 PDFs mention it case-insensitively, 69 with exact case; measured this session with `pdftotext -layout`; OD-36).

- **Full canvas, Dream:** Dream-v0-Instruct-7B at its primary point (`DR-k2`, timing seed 0, see OD-34) vs Qwen2.5-7B-Instruct (`QW-ar`, Dream route) [decided: Ciro, 2026-11-02 (`reviews/2026-11-02-spec-claude-review.md` §1, D1)].
- **Protocol** [decided]: static batches; output forced to the same fixed length for AR and dLLM (as Peng et al. 2510.18480 §4.2.2: AR and block models continue "until the target length is met ... even after an '<eos>' token is produced" [sourced: 2510.18480 §4.2.2, read in the PDF]); one prompt-length bucket per batch; batch from 1 until OOM; the OOM batch is a result; 5 warmup + 10 measured runs per throughput point [decided, `decisions/02` §1.3; this satisfies "at least 3 timing repeats", `decisions/01`].
- **Settings not decided** [proposed: spec-writer, OD-23]: prompts from MGSM-0 (es and en buckets), forced length 512 tokens (the MGSM cap; for Dream, a 512-token canvas, so the prompt plus canvas is within its 2048 limit for MGSM-0 prompts); FLORES prompts at forced length 128 as a second bucket if budget allows; batch values 1, 2, 4, ... until OOM; each measured run uses a different batch of prompts from the bucket.
- **Metrics.** Primary: output words/s, with the numerator the words of the forced-length output [decided: Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 14); OD-37]: B × forced length / wall time ÷ the model's canonical tokens per word in that language (Q0.1). Sensitivity, reported beside the primary: pre-EOS words/s and the share of tokens after each item's first EOS per cell (DT3). Tokens/s secondary; peak memory; OOM batch.
- **Decision per (pair, language, B)** [proposed: spec-writer, OD-37; labels per `preregistration.md` Q2.4]: log(words/s_AR / words/s_dLLM) with a 95% CI over the measured runs. Labels (open intervals; R̂_B is the point estimate of this log ratio): "AR faster" if the CI95 lower end is above 0 and R̂_B ≥ 0.0953; "equivalent" if the CI90 lies inside (−0.0953, +0.0953); "dLLM faster" if the CI95 upper end is below 0 and R̂_B ≤ −0.0953; otherwise "unresolved". The crossover band is from the largest B with "dLLM faster" to the smallest B with "AR faster" that stays so for all larger B. Spanish vs English: descriptive; "differs" if the labels differ at some B.
- **SDE.** With 10 measured runs per side and a run-to-run CV of 2-5% [hypothesis], 2.7-6.9% (t distribution, 18 df): can decide per batch size.
- **Expectations, not results.** On 24 GB, LLaDA is expected to run out of memory at about batch 4 [hypothesis: arithmetic, `decisions/01`]. Literature: Peng et al. report block diffusion (Fast-dLLM v2-7B, "+parallel") ahead of their AR partner, LLaMA-3.1-8B-Instruct, when the batch size is small (e.g., batch size of 2 for 5-shot and batch size of 4 for 0-shot) [sourced: 2510.18480 §5.3.2, p. 13, read in the PDF; their hardware is one A800 80 GB, FP16]; Fast-dLLM v2 reports diffusion "up to 1.5× higher throughput at batch size 64" on the A100, with threshold 0.9 and sub-block cache [sourced: 2509.26328, text describing Fig. 5, read in the PDF]; Kim et al. (2510.04146 §3.5, Fig. 4, read in the PDF) measure block-wise decoding with dual cache, which plateaus near batch 8 at prompt length 128. That is not our setting: our LLaDA and Dream have no cache and no blocks. Their naive, no-block DLM is left out of the batch study because prior work finds it gains nothing from batching (their reference [33]). Peng et al. §5.1.2 report LLaDA's throughput flat across batch sizes 1–64 until out-of-memory [sourced, read in the PDF]. Both support a flat throughput for our full-canvas models.
- **What changes in the plan.**
  - The crossover band and OOM batch are the result. A crossover at B ≤ 2 in both languages means the dLLM advantage is single-user only on the L4.
  - Fast-dLLM v2 is Peng's block model, but not the same pair: Peng pairs it with LLaMA-3.1-8B-Instruct, on one A800 in FP16; we pair it with Qwen2.5-7B-Instruct, on an L4 in bf16. If Fast-dLLM v2 with sub-block cache stays ahead of Qwen2.5-7B up to its OOM batch, or crosses earlier, neither result settles a conflict between the two papers, because the AR partner, the hardware and the precision all differ. It is one GPU and one engine (§17).
  - Going beyond LLaDA's OOM batch needs an 80 GB GPU; requesting one is a human decision [decided: a larger GPU "can be requested if a question needs it"].
- **Shells:** F2.2, T2.2.

### Q2.5 [decided: Ciro, 2026-11-02: no measured experiment] (descriptive)

- **Question.** When requests share a static batch, how many forward passes are wasted waiting for the slowest request, for Fast-dLLM v2 with τ = 0.9 (which waits within each sub-block) and for the AR (which waits for its longest output), in Spanish and in English? Estimated from batch-1 traces only, no extra GPU time.
- **Method** [proposed: spec-writer, OD-38]: for B ∈ {2, 4, ..., 64}, draw 10,000 random batches of B items from the same language (and prompt bucket). Fast-dLLM v2: wasted fraction = Σ over sub-blocks (max − mean of per-row forwards) / Σ max, using each item's per-sub-block forward counts from `V2-t0.9` traces. AR: (max − mean output length) / max. LLaDA and Dream: zero by construction under fixed steps (stated, not estimated).
- **Batching protocol for Q2.4** [decided]: static batches with forced output length, as above. An AR curve with HF continuous batching is an optional add-on, labelled as an engine ceiling, not as the paradigm comparison [proposed, optional; deferred to the cut discussion, Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, items 18 (e) and 22); OD-80; `decisions/01` Q2.5 says it "could be added"]; it is not costed in §12.
- **Statistics.** Descriptive; Monte Carlo intervals.
- **Why** [decided text]: it explains the Q2.4 result and it is issue #12's batching hypothesis for `threshold` (stragglers). Adding that hypothesis to `vault/50-maps/open-questions.md`, or dropping it with a reason, is a human step (§13).
- **Shell:** F2.7.

### Q2.6 [decided: Ciro, 2026-11-02: measure it] (validity check before any speed claim)

- **Question.** In our dLLM loop (timing mode) for each dLLM, in the AR HF `generate` path and in the AR through our loop, what share of the measured wall time is GPU kernel time, and how much is Python/CPU overhead?
- **How** [decided]: PyTorch profiler; sum kernel durations from the exported Chrome trace, and record the overlap (sum minus union, `gpu_kernel_overlap_s`). Switch to the union only if a profile shows the overlap is material [decided: Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 12); OD-88]. Not `key_averages()`: the serving paper reports that its summary "returning exactly twice the true value in our profiler build" [sourced: 2608.23807 §IV-C, read in the PDF].
- **Cells** [proposed: spec-writer, OD-39]: MGSM-0, 20 items per language per path, batch 1, at the primary point of each dLLM; the same for one batch size above 1 for the Q2.4 models.
- **Rule** [decided that a bar exists; the bar is [proposed] 70%, `decisions/01` §6; OD-40]: a path whose kernel share is below the bar has its speed results labelled "overhead-bound". Using the CI [proposed: spec-writer]: "passes" if the lower 95% bound ≥ 70%; "overhead-bound" if the upper bound < 70%; "borderline" otherwise, reported with that label.
- **Why** [decided text]: the serving paper reports that "only 2.511 s (24.4%)" of a 10.28 s LLaDA-8B + D2F generation on an H200 at batch 1 is GPU kernel time [sourced: 2608.23807 §IV-C, read in the PDF]. If our loop is like that, our speed numbers measure our code, not the model or the planner.
- **What changes in the plan.** "Overhead-bound" for a dLLM path → no speed claims for that model until the loop is optimized [agent's call, `decisions/01` §6]; quality and forward-pass results are unaffected. "Overhead-bound" for the AR HF path → the Q2.3/Q2.4 ratios are reported with that label on both sides.
- **Shell:** T2.2 (GPU-kernel share column).

### Q2.7 [decided: Ciro, 2026-11-02] (scope decision, not an experiment)

- **Decision.** Primary AR baseline: Hugging Face `generate` with KV cache (SDPA, bf16), on the same L4, with the same prompts and token cap as the dLLMs. Check: the AR through our own decode loop in timing mode, the same code path as the dLLMs; Q2.6 reports the kernel share of both paths.
- **Out of scope, with reasons** [decided]: optimized engines (vLLM, SGLang), because our dLLMs run in a research loop with no engine of comparable maturity. Optimized AR against a research-loop dLLM would mostly measure engineering. For scale, dInfer reports about 10× over Fast-dLLM from algorithmic changes (new decoding methods) and system changes together, on LLaDA-MoE with 8×H800 [sourced: 2510.08666, abstract and §4.2, read in the PDF]. Speculative decoding: it is a project in itself.
- **Stated limitation:** Uno (2609.04010) says that "practical acceleration should be evaluated at realistic batch sizes", and it uses speculative AR baselines (EAGLE-3, DFlash) [sourced: 2609.04010, introduction, read in the PDF]. Our results speak only to same-engine comparisons.
- **Reported (descriptive):** per AR model, the ratio t_our-loop / t_HF-generate per item at batch 1, in T2.2.

### Q2.8 [agent's call: conditional on the Nemotron GPU gate] (same-weights paradigm contrast)

- **Condition.** Runs only if Nemotron-Labs-Diffusion-8B passes its GPU smoke test (§11.2). If the gate fails, Q2.8 is dropped and the drop is recorded in `deviation-log.md` Part 2. Status listed in `open-decisions.md` (OD-4).
- **Question.** On MMLU-ProX-Lite and FLORES+ (primary; MGSM and IFEval descriptive), is the score difference Nemotron diffusion mode (τ = 0.9, block 32) − Nemotron AR mode (greedy, KV cache, same weights) more negative in Spanish than in English, and how do speed and cost compare (Q2.3 metrics)?
- **Contrast, statistics, outcomes:** as Q2.1, with its own Holm family, m = 2 (2 benchmarks); δ = 5 pp / 2 chrF++.
- **SDE.** MMLU-ProX 4.9-8.2 pp (depends); FLORES 0.78-1.45 (can decide).
- **Why:** it is the only contrast that isolates the decoding paradigm from training differences [decided text].
- **What changes in the plan.** *Yes:* diffusion decoding itself costs more in Spanish, with training held fixed; that strengthens the E3 motivation. *No:* the paradigm alone does not create a language gap on these benchmarks; any Q2.1 "Yes" is then more likely a training difference [hypothesis]. *Reverse / inconclusive:* reported.
- **Shells:** T2.1 (rows for the same-weights pair), F2.1.

### Q2.9 [decided: Ciro, 2026-11-02]

- **Question.** On MGSM at batch 1, does the per-problem wall-clock ratio LLaDA-8B-Instruct (2 tokens per step, cap 512) / Llama-3-8B-Instruct grow more from 0-shot to 8-shot native CoT in Spanish than in English? (Consistency fix 2026-11-02: LLaDA at 2 tokens per step, not 1.)
- **Cells.** `LL-k2` and `LM-ar` on MGSM-0 and MGSM-8, es and en, timing mode, batch 1, on the fixed 100-item subsample per language (LLaDA; Llama-3 runs all 250 and the analysis uses the same 100). Secondary pairs: `DR-k2` (seed 0) vs `QW-ar@dream` on the 100-item subsample; `V2-t0.9` vs `QW-ar@v2` on all 250. Plus one largest-batch point for the block and AR models [decided].
- **Primary outcome.** Per item, I = [log(t_LL / t_LM) at 8-shot − log(t_LL / t_LM) at 0-shot]_es − [the same]_en.
- **Secondary** [decided]: the same interaction for Dream vs Qwen2.5-7B and Fast-dLLM v2 vs Qwen2.5-7B (expected near zero for block and AR models [hypothesis]); MGSM accuracy 8-shot vs 0-shot, per language and model.
- **Statistics.** Paired bootstrap over items; one primary contrast, no Holm [proposed: spec-writer]; δ = 10%.
- **SDE.** 5.8-15.0% at n = 100: depends on the variance. The planning arithmetic expects an interaction of about 18% for LLaDA [hypothesis: (1.22 / 1.03) − 1 from the [planning] es/en full-canvas cost ratios in `decisions/04` §7, reported by agent].
- **Context check.** Dream at 8-shot Spanish is about 1250 + 512 tokens against its 2048 limit [reported by agent, [planning]]; overflow is checked per item with the tokenizer before any run (the bench does this, `bench/plan.py` `prompt_problems`, read by me). Overflowing items are excluded from Dream's Q2.9 cells in both languages and counted [proposed: spec-writer].
- **Why** [decided text]: no paper in our folder crosses prompt length with language (a keyword search over the 84 extractions by an agent, `decisions/04` §7; see §15).
- **What changes in the plan.** *Yes:* full-canvas dLLMs pay an extra Spanish cost for long prompts; Spanish few-shot or long-context use favors the AR more than English use does; E3a-2's seconds-per-item axis must state the prompt length. *No:* prompt length and language do not interact for this pair. *Reverse / inconclusive:* reported. No run depends on Q2.9.
- **Shell:** F2.4.

---

## 5. E3a. Amount of parallelism and published planners, es vs en

### E3a-1. Fixed tokens per step

- **Cells.** `top-k` × `co-reveal` with k ∈ {1, 2, 4, 8}, block length and token cap fixed, each model's default ordering score (confidence for Fast-dLLM v2 and Nemotron, low-confidence for LLaDA, entropy for Dream). k = 1 stays in the sweep [decided: Ciro, 2026-11-02, reconfirmed]; it is the E3a reference cell and, for LLaDA and Dream, the authors' quality setting.
  - Fast-dLLM v2 (tier 1): `V2-k1`, `V2-k2`, `V2-k4`, `V2-k8` on MGSM-0, FLO, IFE.
  - LLaDA (tier 1): `LL-k1`, `LL-k2`, `LL-k4`, `LL-k8` on MGSM-0, FLO (`LL-k2`, `LL-k4` shared with E2).
  - Dream (tier 2): `DR-k1`, `DR-k2`, `DR-k4`, `DR-k8` (2 seeds) on MGSM-0, FLO.
  - Nemotron (tier 2, if gated in): `NM-k1` ... `NM-k8` on MGSM-0, FLO, IFE.
- Benchmarks: MGSM, FLORES, plus IFEval for block-diffusion models only [decided: Ciro, 2026-11-01].
- k = 1 is the costliest point: for LLaDA and Dream about 53% of the sweep's forward passes per model and benchmark (1 / (1 + ½ + ¼ + ⅛) = 0.533) [hypothesis: cost proportional to forwards; arithmetic checked]. Keeping k = 1 only on a 100-item subsample is a budget cut option, not decided; its price in SDE is in §2.8.
- If k = 1 were dropped, Q3a.1 and Q3a.2 become slopes from k = 2 to k = 8 [decided text].

### Q3a.1 [decided: Ciro, 2026-11-01]

- **Question.** Per model (Fast-dLLM v2, LLaDA; Dream and Nemotron tier 2), when the dLLM reveals k = 4 tokens per step, does its score drop more in Spanish than in English, each language measured against its own k = 1 point, on MGSM (accuracy), FLORES (chrF++) and IFEval (prompt-level strict; block models only)?
- **Primary cell:** k = 4 [decided via shell T3a.1, "DiD at k = 4"]. Contrast per item: DiD = (s_es(k=4) − s_es(k=1)) − (s_en(k=4) − s_en(k=1)); FLORES corpus-level on resamples.
- **Secondary** [proposed: spec-writer, OD-41]: the DiD at k = 2 and k = 8; a trend test (slope of the DiD on log₂ k).
- **Per-word matching check** [decided that it is checked; method proposed: spec-writer, OD-42]: for each language, interpolate the score against words per forward (output words / NFE) linearly in log scale between the k points; compare es and en at the words-per-forward value of English k = 4. The answer "changes" if the per-word DiD gets a different outcome label from the per-token one.
- **Metrics.** As listed; plus parse/extraction failures and language fidelity per k (descriptive).
- **Statistics.** Holm over model × benchmark: tier 1, m = 5 (Fast-dLLM v2 × 3 + LLaDA × 2); tier-2 models form their own family. δ = 5 pp / 2 chrF++.
- **SDE.** MGSM 8.4-14.0 pp and IFEval 5.7-9.5 pp: **cannot decide at this n**; FLORES 0.86-1.61: can decide.
- **What changes in the plan.** *Yes:* parallel decoding costs more quality in Spanish; E3b is motivated on quality grounds too. *No:* parallelism degrades both languages equally (on that benchmark). *Reverse:* reported. Q3a.1 and Q3a.2 both "No" → E3b loses its Spanish motivation [agent's call, `decisions/01` §6]; it then runs only as a generic anti-adjacency study or is deprioritized (human decision, OD-6).
- **Shells:** F3a.1, T3a.1, T3a.2.

### Q3a.2 [decided: Ciro, 2026-11-01]

- **Question.** Per model and benchmark (as Q3a.1), does the broken-word rate per 100 words rise more from k = 1 to k = 4 in Spanish than in English? This is H-001 on standard benchmarks with an English control.
- **Contrast.** DiD of the pooled broken-word rate: (BW_es(4) − BW_es(1)) − (BW_en(4) − BW_en(1)), recomputed per resample.
- **Precondition.** The broken-word metric passes the validation gate in both languages (§11.3). If it fails in a language, Q3a.2 is reported as exploratory only.
- **Statistics.** Holm over model × benchmark, m = 5 (tier 1); δ = 1 broken word per 100 words.
- **SDE.** IFEval 0.44-0.88: can decide; MGSM 0.65-1.30 and FLORES 0.54-1.07: depends.
- **Secondary (exploratory):** per subtype (non-word, splice, duplicate); per k; the within-run comparison of co-committed vs separately committed words (it selects on confidence, so it has no decision value).
- **What changes in the plan.** *Yes:* the H-001 contrast holds on standard benchmarks with a control; E3b is motivated. *No:* parallelism adds broken words equally in both languages; E3b's Spanish-specific motivation weakens (Q3b.3 becomes the only Spanish question). *Reverse:* reported.
- **Shells:** F3a.2, T3a.1.

### Q3a.3 [decided: Ciro, 2026-11-01] (gate for E3b)

- **Question.** At the E3b setting (top-k k = 4; for threshold models also at τ = 0.9), what percentage of generated Spanish multi-token words had two or more of their pieces revealed in the same forward pass?
- **Definition** [proposed: spec-writer, OD-43]: exposure = (Spanish multi-token words, in outputs before the first stop, with at least two pieces committed in the same forward) / (all Spanish multi-token words), pooled over the model's E3b guard benchmarks. Also reported: the % of multi-token words whose pieces cross a block or sub-block edge (for block models, a sub-block edge serializes pieces by construction [hypothesis]).
- **Cells.** `V2-k4`, `V2-t0.9`, `LL-k4` (and `DR-k4`, `NM-k4` in tier 2); trace mode (needs per-step commit records).
- **Rule** [decided that a threshold fixed in advance exists; value [proposed] 10%, OD-44; zone default decided, Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 3)]: E3b runs for the model unless the upper 95% bound of the Spanish exposure at k = 4 is below 10%. In the zone where the point estimate is below 10% and the upper bound is at or above 10%, E3b runs (the default). Decisive input: the main-run k = 4 cells (`V2-k4`, `LL-k4`; `DR-k4` and `NM-k4` in tier 2) on non-pilot items; the pilot's exposure is a preview only.
- **What changes in the plan.** Below threshold → no E3b for that model (saves its E3b hours, §12).
- **Shell:** T3a.2.

### E3a-2. Published planners at matched cost

- **Planners per model** (applicability table §2.5; tier 1 in E3a-2):
  - Fast-dLLM v2: model default (`V2-t0.9`, from E2); `threshold` at two more τ values (0.7, 0.8 [proposed: spec-writer]); Fast-dLLM `factor`; EB-Sampler; PARD (published-only; leftmost accepted prefix under a threshold, 2607.24306 §3); DUS (published-only; only if a CPU check shows it applies with sub-block 8, OD-45); plus the E3a-1 top-k points.
  - LLaDA E3a-2 (9 cells, 49 h, inside the 192 h; status: deferred to the cut discussion (OD-46); cut X2 removes it) [proposed]: `factor`; EB-Sampler; DUS; plus the E3a-1 top-k points. `threshold` is not run under pure diffusion.
  - Dream (tier 2): `factor`, EB-Sampler, DUS, plus top-k.
- **Budget points:** 2-3 per planner per model [decided]. Default 3 [proposed: spec-writer]. Parameter values (τ, factor f, EB γ, PARD threshold, DUS dilation) are calibrated on the pilot items, pooled over es and en, to the cost target of 0.292 forwards per token (the mean of 1/k for k = 2, 4 and 8) [decided: Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 2)]. The grid of values per planner is fixed before the pilot by the closest value in log space, ties to the smaller one (OD-70; the grid values stay open until then). One value per budget point is used in both languages [proposed: spec-writer, OD-46]. Calibration never uses main-analysis items.
- **Benchmarks:** MGSM, FLORES, plus IFEval for block models (the E3a set) [agent's call: spec-writer, OD-47].
- **Curves:** quality against forward passes per output word, and against seconds per item once timing exists [decided].

### Q3a.4 [decided: Ciro, 2026-11-01]

- **Question.** Per model and benchmark, in Spanish, which published planner gives the highest score at each level of forward passes per output word?
- **Cost levels** [proposed: spec-writer, OD-48]: the Spanish forwards-per-word values of that model's top-k k = 2 and k = 4 cells. Each planner's score at a level is interpolated linearly in log(forwards per word) between its two neighbouring budget points; no extrapolation (a planner that does not reach a level is "not reached").
- **Decision per level** [decided: Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 7); OD-48]: The top planner is the argmax of the full-sample Spanish score at that level and is fixed; it is not re-selected in resamples (`reviews/2026-11-02-spec-claude-review.md` §1, D4). For each other planner j, d_j = score(top) − score(j), with interpolation repeated in every resample. Labels, in this order: "tied within δ" if the CI90 of d_j lies inside (−δ, +δ); "top ahead" if the (100 × α)th percentile of d_j is above 0, with one-sided α = 0.025 / (K − 1), where K − 1 is the number of comparisons made with the top planner [decided: Ciro, 2026-11-02, on the orchestrator's recommendation: item 7 read as Bonferroni over the K − 1 comparisons actually made]; otherwise "inconclusive" for j. "Unique best" only if every other planner is "top ahead". K per model (planners applicable at each model, from the applicability table in `decisions/01` §5; a default that equals another listed planner is counted once): Fast-dLLM v2 and Nemotron K = 6 (threshold, top-k, factor, EB-Sampler, PARD, DUS; K = 5 if DUS does not apply with sub-block 8); LLaDA K = 4 (top-k, factor, EB-Sampler, DUS); Dream (tier 2) K = 4 (top-k, factor, EB-Sampler, DUS). Labels and family per `preregistration.md` Q3a.4 (OD-48).
- **SDE.** MGSM 6.8-10.8 pp: **cannot decide at this n**; IFEval 4.6-7.3 pp: depends; FLORES 0.43-0.86: can decide.
- **What changes in the plan.** The Spanish-best planner at each level becomes the baseline Stage 2 must beat in Spanish. "Tied" means no published planner is preferred in Spanish at that cost.
- **Shells:** F3a.3, T3a.3.

### Q3a.5 [decided: Ciro, 2026-11-01]

- **Question.** Per model, benchmark and cost level (as Q3a.4), if the planner is chosen by its English results, how much Spanish score is lost compared with choosing it by its Spanish results?
- **Outcome.** Regret R = S_es(p*_es) − S_es(p*_en), where p*_L is the planner with the highest interpolated score in language L at that level. p*_es and p*_en are fixed from the full sample and are not re-selected in resamples (`reviews/2026-11-02-spec-claude-review.md` §1, D4; Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 8)); the resamples recompute only the scores, so R can be negative (OD-83). The English cost level is defined by the top-k anchor cells, k = 2 or k = 4 (OD-49).
- **Decision** [proposed: spec-writer, OD-49], in this order: "carries over" if the 95th percentile of R is below δ (a loss within the margin means published English rankings carry over [decided text]); else "does not carry over" if the 5th percentile of R is above 0 and the point estimate is ≥ δ; else "inconclusive". "Reverse" does not apply. The labels are exclusive and exhaustive by this order (`preregistration.md` Q3a.5).
- **SDE.** MGSM 5.6-8.9 pp: **cannot decide at this n**; FLORES 0.35-0.70: can decide.
- **What changes in the plan.** "Carries over" → English planner rankings can be used for Spanish at these costs; "does not carry over" → Stage 2 must tune and rank planners in Spanish.
- **Shell:** T3a.3.

---

## 6. E3b. What gets committed together

### 6.0 Arms and rules

- **Setting.** `top-k` with k = 4 [decided]; the model's default ordering score; same cap and block as E3a-1. Arms are matched on the number of positions per step; if fewer than k are eligible, the step reveals fewer and the shortfall and the resulting NFE are reported per arm [decided: Ciro, 2026-11-02, option A]. Results are stratified by model family (block vs full canvas), never pooled [decided].
- **Models.** Fast-dLLM v2 and LLaDA (tier 1), only where the Q2.1 floor gate and the Q3a.3 exposure gate pass; Dream tier 2.
- **Guard benchmarks** [decided]: MGSM and IFEval for block models; MGSM and FLORES for LLaDA and Dream. The broken-word outcome is computed on the outputs of these benchmarks.
- **Languages.** Q3b.1 and Q3b.2 are in Spanish; English arms are needed for Q3b.3 (tier 2) and for the English panel of F3b.1 [priority: proposed: spec-writer, OD-50].
- **Tier-1 arms** [decided names: `co-reveal`, `one-per-word`, `random-paced`; the two controls need names agreed with Ciro]:
  - `co-reveal` = the E3a-1 k = 4 cell (shared).
  - `one-per-word`: at most one piece per word per step; candidates in score order, skipping a candidate whose word already has a piece chosen in this step, until 4 or none left.
  - `random-paced` at fixed k [proposed definition: spec-writer, OD-31]: per step, compute the count c_t that `one-per-word` would reveal from the current state (c_t ≤ 4), then reveal c_t positions drawn uniformly at random (seeded RNG) from the 4 positions `co-reveal` would choose. It matches `one-per-word`'s per-step count and `co-reveal`'s candidate pool, and ignores word identity. ADR-0001 defines `random-paced` by the pace of `word-serial`; this definition paces on `one-per-word` because `word-serial` is tier 2. An active control, not a neutral placebo: random grouping can beat confidence grouping (reported by agent, unverified: 2608.25505 §6.2; ParallelBench).
  - no-adjacent-pair [proposed definition: spec-writer, OD-30]: candidates in score order, skipping any candidate adjacent to a position already chosen in this step, until 4 or none left.
  - shifted-boundary placebo [proposed definition: spec-writer, OD-30]: `one-per-word` applied to fake word boundaries, obtained by shifting every word-start position of the predicted segmentation by one token to the right, which keeps the distribution of pieces per word.
- **Tier-2 arms:** `word-serial`, `word-gated`, DUS, SetCommit (selection only), PARD [decided]. Tier 3: LSP; Learn2PD public checkpoint (LLaDA only). Backlog: CoDR, ReMDM.
- **Word membership of masked positions.** The word rules need to know which word each masked candidate would belong to. At a masked position only a prediction exists, not a final token [sourced: `src/dllm_planners/decoding/types.py:107-113`: a position is valid only while masked, and a reveal writes a token id]. The harness has an output-side word map and only a Qwen 'Ġ' heuristic on the decoding side (reported by the readiness audit §2, agent, unverified). The rule used (for example, the start-of-word marker of the argmax token at each masked position) must be fixed in the planner-interface PR (WP-A) before E3b; it is OD-51.

### Q3b.1 [decided: Ciro, 2026-11-01]

- **Question.** In Spanish with top-k k = 4, does `one-per-word` leave fewer broken words per 100 words than `co-reveal`, without lowering the guard scores beyond the margin? Guard: MGSM and IFEval for block models; MGSM and FLORES for LLaDA and Dream.
- **Primary outcome.** Paired difference of the pooled broken-word rate, BW(`one-per-word`) − BW(`co-reveal`), Spanish, per model × benchmark.
- **Guard (three states, unadjusted; `reviews/2026-11-02-spec-claude-review.md` §1, D3)** [decided: Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 6); OD-52]: for each guard benchmark, the 5th and 95th percentiles of score(`one-per-word`) − score(`co-reveal`) are compared with −δ (−5 pp; −2 chrF++). Per benchmark: **passed** if the 5th percentile > −δ; **harm shown** if the 95th percentile < −δ; **not shown** otherwise. Across the model's guard benchmarks: harm shown on any benchmark gives harm shown; passed on all gives passed; otherwise not shown. The guard's reach is one-sided and unadjusted. Labels follow `preregistration.md` Q3b.1: "Yes, guard passed", "Yes, quality harm shown", "Yes, guard not shown", "Reverse", "Inconclusive" (and "No" when the effect is inside ±δ).
- **Statistics.** Holm over model × benchmark, m = 4 (Fast-dLLM v2 × {MGSM, IFEval}, LLaDA × {MGSM, FLORES}); δ = 1 per 100 words.
- **SDE.** 0.29-0.84 across benchmarks: can decide. Guard reach (one-sided, unadjusted; OD-52): MGSM 3.5-6.1 pp (depends), IFEval 2.4-4.1 pp (can decide), FLORES 0.23-0.47 chrF++ (can decide).
- **Precondition.** Broken-word validation gate passed in Spanish.
- **What changes in the plan.** *Yes, guard passed* (adoption candidate): a word-level grouping rule reduces broken words with no quality cost beyond δ; Q3b.2 decides whether that is about words. *Yes, quality harm shown:* fewer broken words at a quality cost; not adopted. *Yes, guard not shown:* not adopted, and no quality claim and no cost claim are made (Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 6)). *No:* word-level grouping does not change broken words at k = 4; the word rules of tier 2 are deprioritized. *Reverse:* reported.
- **Shells:** F3b.1, T3b.1.

### Q3b.2 [decided: Ciro, 2026-11-01]

- **Question.** In Spanish at k = 4, is the `one-per-word` reduction in broken words larger than the reduction from no-adjacent-pair and from the shifted-boundary placebo?
- **Contrasts.** BW(`one-per-word`) − BW(no-adjacent-pair) and BW(`one-per-word`) − BW(shifted-boundary placebo), per model × benchmark.
- **Outcomes** [labels per `preregistration.md` Q3b.2, in this order; OD-53]: *No (adjacency)* if the CI90 of Δ_adj (one-per-word minus no-adjacent-pair) lies inside (−1, +1); the note "placebo also differs" is added if the placebo contrast is also a Yes. *No (any boundary-like constraint)* if the CI90 of Δ_plc (one-per-word minus shifted-boundary placebo) lies inside (−1, +1). *Reverse* if Δ_adj or Δ_plc is Reverse after Holm. *Yes (word identity matters beyond adjacency)* if both Δ_adj and Δ_plc are Yes (negative after Holm); that would be new. Otherwise *Inconclusive*. The adjacency reading is a hypothesis: the adjacency-based planners DUS (2506.19037) and SetCommit (2610.31120) are built on it, but neither paper measures broken words (DUS Table 11 measures spacing on LLaDA-8B-Base; SetCommit Fig. 3 measures GSM8K accuracy) [sourced, read in the PDFs].
- **Statistics.** Holm over model × benchmark × control, m = 8; δ = 1.
- **SDE.** 0.31-0.90: can decide.
- **What changes in the plan.** *Yes:* word-aware planners (tier 2 `word-serial`, `word-gated`) are worth building for Stage 2. *No (adjacency):* Stage 2 uses generic anti-adjacency planners (DUS, SetCommit selection); word rules add nothing.
- **Shell:** F3b.1.

### Q3b.3 [decided: Ciro, 2026-11-01] (tier 2)

- **Question.** Is the `one-per-word` reduction of broken words larger in Spanish than in English?
- **Contrast.** [BW_es(`one-per-word`) − BW_es(`co-reveal`)] − [BW_en(`one-per-word`) − BW_en(`co-reveal`)], per model × benchmark; Holm m = 4; δ = 1.
- **SDE.** At ρ = 0.3-0.5 (§2.8, main): MGSM 0.42-1.00 (can decide, at the edge), IFEval 0.29-0.68 (can decide), FLORES 0.42-0.99 (can decide). At ρ = 0 (sensitivity): IFEval 0.41-0.81 (can decide); MGSM 0.60-1.20 and FLORES 0.59-1.19 (depend). ρ = 0.3-0.5 is the main value [decided: Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 9); OD-75].
- **What changes in the plan.** *Yes:* the word-level effect is specific to the high-fertility language. *No:* it is language-general. Needs the English validation gate.
- **Shell:** F3b.1.

### Q3b.4 (backlog)

- **Question.** Is preventing broken words (word-level grouping) as good as repairing them (remasking methods such as CoDR)?
- **Status.** Backlog [decided text]. It needs revocable commits, a change to the shared planner interface (a PR with human review, `AGENTS.md`). No cells, no decision rule, no cost in this spec.

---

## 7. Comparability

Issue #14 asks that every comparison hold hardware, batch size, seed, prompt template and step budget constant.

| Factor | How it is enforced | Where it cannot be held, and what is matched instead |
|---|---|---|
| Hardware | Every measurement on a Google Cloud L4 24 GB, bf16, SDPA [decided]. The manifest records the GPU (`trace/manifest.py`, reported by the readiness audit as existing) and must record GPU exclusivity, which is `None` today (reported by the audit, `manifest.py:87`, agent, unverified). Every row of the results CSV carries `gpu_name` and `gpu_exclusive`. | Running quality-only grids on a faster GPU is still open [decided: open until pilot timings exist, `decisions/04` §8]. If done: all cells of one question's contrast run on the same GPU type; timing always stays on one L4. bf16 numerics can differ across GPUs, so greedy outputs could change [hypothesis]. Listed as a risk (§17). |
| Batch size | Quality runs at batch 1 for every model. Q2.3 and Q2.9 at batch 1. Q2.4 compares dLLM and AR at the same B. | The OOM batch differs by model, so at large B only the model that still fits has a point; the OOM batch is reported as a result. |
| Seed | Per-item seed derived from the cell seed and the item id (`sample_seed`, bench), the same in every cell [sourced: `ARCHITECTURE.md` "Determinism"]. Greedy models draw nothing. | Dream is sampled (T 0.1, top-p 0.9; 2 seeds) while every other model is greedy [decided: Ciro, 2026-11-02]: temperature 0 collapses the Instruct model (issue #56 of DreamLM/Dream, reported by agent, unverified). Matched instead: common random numbers (same seed per item in every Dream cell), and the seed-averaged item score. Bitwise identical GPU outputs across runs are a hypothesis (`ARCHITECTURE.md`). |
| Prompt template | Within each pair, the same benchmark prompt and the same token cap in es and en. Qwen pairs: the AR gets the dLLM's rendered prompt ids (`dllm-ids`), so both see identical ids. | LLaDA vs Llama-3 use different chat templates and tokenizers (`own-template`) [sourced: `configs/models.yaml`]; matched instead: the same prompt text and cap. Nemotron diffusion vs AR mode share weights and template. On the `dllm-ids` route the AR reads the default system prompt the Qwen2.5 template injects, which its own template would not add [sourced: `ARCHITECTURE.md`, "Known gap"]. |
| Step budget | The token cap is identical in es and en within each model × benchmark [decided], so full-canvas models get the same canvas and step count in both languages. | dLLM and AR step budgets differ by design: the AR takes one forward per token and stops at EOS; LLaDA and Dream take cap / k forwards and never stop early; threshold models take a text-dependent number. Matched instead: the same cap, the output cut at the first end-of-text token, and cost reported as forwards, FLOPs and seconds per item and per word. In Q2.4 the output length is forced equal for both. |
| Decoding paradigm and training | — | Each pair also differs in post-training (§17). Only Q2.8 holds the weights fixed. |
| Model size | Pairs are 7-8B. | LLaDA vs Llama-3 is a size match only, with different tokenizers; Q0.1 measures the tokenizer difference. |

No comparison in this spec claims more control than the table states.

---

## 8. Frozen versions

### 8.1 Code

- Spec written from commit `ea75b8c7b0a9411c96e9d6d0853003cb93a051b0` (`FROZEN_COMMIT`). Each run records the git SHA and dirty flag it started from in its manifest (the manifest already holds them, `ARCHITECTURE.md` research-code conventions; `AGENTS.md`).

### 8.2 Models

| Model | HF id | Revision | Source |
|---|---|---|---|
| Fast-dLLM v2 7B | `Efficient-Large-Model/Fast_dLLM_v2_7B` | `0661abf5f9f0ee338970d091052a26c8efa51974` | `configs/models.yaml` |
| LLaDA-8B-Instruct | `GSAI-ML/LLaDA-8B-Instruct` | `08b83a6feb34df1a6011b80c3c00c7563e963b07` | same |
| Dream-v0-Instruct-7B | `Dream-org/Dream-v0-Instruct-7B` | `05334cb9faaf763692dcf9d8737c642be2b2a6ae` | same |
| Qwen2.5-7B-Instruct | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` | same |
| Llama-3-8B-Instruct (gated) | `meta-llama/Meta-Llama-3-8B-Instruct` | `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2` | same |
| Nemotron-Labs-Diffusion-8B | `nvidia/Nemotron-Labs-Diffusion-8B` | **to pin (human step).** Candidate reported by the 2026-11-02 models note: `16c67f0560b912e93e0cabb6e0c4f5c3086d95fc` (agent, unverified) | not in `configs/models.yaml` |

### 8.3 Datasets [reported by agent via the HF API, 2026-11-02, `decisions/04` §4; freezing is a human step]

| Dataset | Revision | License | Gated | Splits |
|---|---|---|---|---|
| `juletxara/mgsm` | `b2f13d426afe3be8d69a7e739b36724db8b66bbc` | cc-by-sa-4.0 | no | train 8 / test 250 per language |
| `google/IFEval` | `966cd89545d6b6acfd7638bc708b98261ca58e84` | apache-2.0 | no | train 541 |
| `BSC-LT/IFEval_es` | `9d595fc42ac6df86998633aaa79c2ab17dfb1851` | cc-by-4.0 | no | test 541 |
| `li-lab/MMLU-ProX-Lite` | `e82aafb9460529687d3c7e51b401d8dd1dd309dd` | MIT (per the MMLU-ProX card) | no | test 588 / validation 70 |
| `openlanguagedata/flores_plus` | `1147e2dc59f37fbb5c22fd8478770de02cd399f9` | cc-by-sa-4.0 | auto, a human must request access | dev 997, devtest 1012 [reported: vault note `2026-10-31-bilingual-benchmarks.md`, row 4; not checked against the Hub; confirmed only after access is granted] |

Each converted JSONL also records its sha256 (the bench already does, `bench/spec.py`, read by me) and the HF repo and revision (missing today; readiness audit §3).

### 8.4 Tools

| Tool | Version | Status |
|---|---|---|
| Python | 3.11 | `.python-version` [sourced] |
| torch | 2.9.1 (cu128 wheel) | `pyproject.toml` [sourced] |
| transformers | 4.57.6 | `pyproject.toml` [sourced] |
| numpy | ≥ 2.4.6 (exact version: to pin from `uv.lock`) | `pyproject.toml` |
| wordfreq | ≥ 3.1.1 (exact: to pin) | `pyproject.toml` |
| pyspellchecker | ≥ 0.9.1 (used by `broken_words@1`, replaced by Hunspell) | `pyproject.toml` |
| lm-eval | 0.4.13 | approved, not yet added [decided: Ciro, 2026-11-02] |
| sacrebleu | 2.6.0 | approved, not yet added |
| spaCy + `es_core_news_sm` | to pin | approved |
| `spylls` + Hunspell dictionaries (es_*, en_US, en_GB) | to pin (dictionary source and version) | approved |
| fastText + `lid.176` | to pin (model file sha256) | approved |
| `language-tool-python` + LanguageTool server, Java ≥ 17 | to pin | approved |
| NVIDIA driver, CUDA runtime | recorded per run | — |
| Claude Code (this spec run) | 2.1.316 | `specs/comparison_experiment/run-env.txt` [sourced] |

### 8.5 Papers in the folder

All 84 PDFs listed in `literature/papers.txt` are present in `literature/pdfs/` (checked with `ls`, 84 files). Versions are the arXiv stamp on page 1 of each local PDF [sourced: `pdftotext -l 1 <pdf> - | grep arXiv:`, run in this session]. The table is in Appendix A.

Papers cited by the decision files or notes but **not in the folder** (version unknown; claims from them are second hand): CaRE 2607.24763; Language Confusion Benchmark 2406.20052; GSM1k 2405.00332; MGSM 2210.03057; MMLU-ProX 2503.10497; NEWR 2410.18836; Command A 2504.00698; vLLM 2309.06180; SDAR 2510.06303 (pruned); McHugh 2012 (kappa).

### 8.6 Machine translation by us

Issue #14 asks for the saved Haiku translations. **Not applicable:** no input of this experiment was machine-translated by us. Checked in `decisions/04` and `vault/10-research/investigations/2026-10-31-bilingual-benchmarks.md`:
- MGSM: human translation (reported by the benchmarks note, citing the MGSM paper; not read by me).
- IFEval_es: native translator, some instructions adapted (reported by the benchmarks note, agent, unverified).
- FLORES+: parallel human references.
- MMLU-ProX: translated **by its authors** with an LLM and expert review (reported by the benchmarks note: "traducción por LLM con revisión experta (ES 4.59/5)", agent, unverified). That is machine translation by the dataset authors, not by us; it is a stated caveat (§17).
- The Haiku ablation that issue #14 proposes (translating the 250 English MGSM items) is not in the decided design (OD-60).

---

## 9. Hardware and protocol

- **GPU:** Google Cloud VM with one NVIDIA L4 24 GB [decided]. A larger GPU only if a question needs it (for example the LLaDA and Dream batch sweeps beyond OOM), requested and recorded [decided].
- **Numerics:** bf16 (`default_dtype: auto`, bf16 where supported [sourced: `configs/models.yaml`]); attention SDPA.
- **Quality and trace runs:** `scripts/bench.py run` on experiment specs, batch 1, trace mode (per-step records needed for exposure and E3b).
- **Timing protocol** [decided, `decisions/02` §1.3]:
  - a timing mode with no per-forward synchronization: CUDA events per forward, synchronize only at item edges; the trace loop syncs at every forward today [sourced: `decoding/loop.py:36`], so its `wall_s` is not a speed measure [sourced: `ARCHITECTURE.md`];
  - model load outside the timer; warmup excluded;
  - 5 warmup + 10 measured runs for throughput points;
  - static batches with forced output length for the batch sweep; one prompt-length bucket per batch;
  - GPU exclusivity recorded, plus one `nvidia-smi` snapshot per run.
  - Invariance test required before use: timing mode produces the same tokens and NFE as trace mode for the same seed (readiness audit WP-F).
- **Timing order and clocks (DT4):** timed runs are interleaved in a seeded random order; clocks, temperature, power state, run index and order seed are recorded; a flag for clocks below 95% of the session maximum; no exclusions [proposed, OD-72; `preregistration.md`, timing protocol].
- **Batch-1 item timing (Q2.3, Q2.9)** [proposed: spec-writer, OD-34]: 5 warmup items (excluded), then each item timed once; p50/p95 over items.
- **GPU-kernel-share check (Q2.6):** `torch.profiler`, Σ kernel durations from the Chrome trace / wall time.
- **AR timing:** `scripts/speed_ar.py` already implements warmup, one sync before and after each timed `generate`, the batch ladder to OOM, `--fixed-length`, p50/p90 and peak allocated memory [sourced: `speed/ar.py:41-52, 169-197, 314-347`; the batch ladder is `run_ladder` at `speed/ar.py:351`]. Missing: p95, reserved memory, GPU exclusivity.

---

## 10. Harness work required before each experiment

What exists at `FROZEN_COMMIT` and what is missing, from the readiness audit (`vault/10-research/investigations/2026-11-02-harness-readiness-audit.md`, agent, unverified; line numbers approximate), with the facts I re-read marked. WP-x are the audit's work packages. Shared contracts (planner interface, trace schema, model registry, the results CSV) go through a PR with human review (`AGENTS.md`).

| Before | Exists | Must be built |
|---|---|---|
| **E0** | output-side word map (`WordMap.from_token_ids`) | fertility measurement per tokenizer (`tokenization/` lists it as planned, `ARCHITECTURE.md`); FLORES+ converter (needs gated access); the word definition (OD-24); a CPU check of tokenizer identity within the Qwen pairs |
| **Pilot and E2 quality** | single loop with NFE counted inside; adapters for Fast-dLLM v2, LLaDA, Dream and AR; chat templates; output cut at first EOS; manifest with SHA, model revision, versions | WP-G dataset converters for MGSM (0 and 8 shots), IFEval/IFEval_es, MMLU-ProX-Lite, FLORES+ from pinned revisions, with paired es/en ids and a pilot-split field (today only `es-handwritten-v1.jsonl`, and `read_dataset` rejects unknown fields); FLORES newline stop or cut; WP-E bench additions: per-cell `eos_suppress` (and `logits_eos_inf`), per-benchmark caps [sourced: `bench/spec.py:47-49` has no per-cell `max_new_tokens` or EOS key]; WP-H scoring (lm-eval replay test on CPU first, or re-implemented scorers) with the approved dependencies; WP-I language metrics (`broken_words@2` for es and en with splice and foreign classes — today Spanish only [sourced: `metrics/words.py:90, 98`]; LID; LanguageTool; validation statistics); WP-K statistics (10,000 resamples — today 2,000 [sourced: `analysis/aggregate.py:52`]; cross-model and cross-language pairing, which `analysis/paired.py` does not do; corpus chrF++ on resamples; Holm; equivalence); WP-L the results CSV and the plot/table scripts; dataset revision in the manifest; AR quality outputs (OD-16); Nemotron: WP-C adapter, registry entry and "same weights" pair type, after its GPU gate |
| **E2 timing** | AR speed script (`src/dllm_planners/speed/ar.py`, batch ladder, `--fixed-length`); required: the HF `generate` timing path saves its output ids (`src/dllm_planners/speed/ar.py` lines 326–334 discard them today, so seconds per word for the primary AR path would have no data) | WP-F timing mode for the dLLM loop (`decode(..., timing=True)`) with the invariance test, `speed_dllm.py`, profiler runs, reserved memory and p95; WP-D batched dLLM decoding with forced length (`DecodeState` is 1-D today; without an attention mask, batches need prompts of identical length [hypothesis, audit]); Fast-dLLM v2 sub-block cache mode (`use_block_cache`) with parity; AR through our loop in timing mode; WP-J analytic FLOPs and bytes (architecture dimensions and KV read/write role in the trace, WP-B) and the straggler estimate |
| **E3a-1** | `top-k` for full-canvas models (`steps_fraction`), `threshold` | `topk` rate kind in the bench for block models; exposure metrics (co-commit within a forward; block and sub-block edge crossing); start-of-word markers per vocabulary for LLaDA and Nemotron (unverified) |
| **E3a-2** | — | `factor`, EB-Sampler, DUS, PARD as count or grouping rules, each with its research note first (`AGENTS.md` research-first); budget calibration on pilot items |
| **E3b** | `CoReveal` only | WP-A planner-interface PR: word membership of masked candidates, a seeded RNG for random rules, shortfall reporting per step (today an empty selection is rejected for non-empty count rules, `ARCHITECTURE.md` invariants); the tier-1 grouping rules and controls; names agreed (OD-30) |
| **All GPU runs** | `bench.py plan` validation and hours estimate | WP-M L4 runbook update (7B/8B, Java 17, `lid.176`, Hunspell dictionaries) and dependency installation |

---

## 11. Preconditions

### 11.1 Large models only
Only the large models listed in §2.1 are in scope; the small models and their AR partners are excluded, the pilot included [decided: Ciro, 2026-11-02].

### 11.2 Nemotron GPU gate
A human-run GPU smoke test of `ar_generate` and `generate` on real weights (about 17 GB; the 3B at 7.7 GB could go first), plus a parity test of our adapter against both [decided text, `decisions/03` §1]. CPU checks found it loads on `transformers==4.57.6` (reported by agent as a CPU measurement on a tiny random-weight model; unverified by me). The download is over 2 GB, so it needs approval (`AGENTS.md`). Pass → Nemotron enters E0, E2 (with Q2.8) and E3a tier 2. Fail → Q2.8 is dropped and recorded in the deviation log.

### 11.3 Broken-word metric validation, per language [decided, `decisions/02` §5]
- Gate: precision ≥ 0.80 as a point estimate, with the Wilson lower bound reported; stratified recall ≥ 0.80; Cohen's kappa ≥ 0.60 on a double-labelled subset (McHugh 2012, cited by the metrics note; not in the folder).
- Labels per language: about 100 flagged words, 400-800 random unflagged multi-token words, and 100 words double-labelled by two students.
- Status: 0 of 50 Spanish human labels exist and there is no English sheet [reported by `decisions/02` §5 and issue #14].
- For scale: at p = 0.80 and n = 100 the Wilson 95% lower bound is 0.711 [computed in this session].
- The sheet is split into a development half (to tune τ_Z) and a test half (for the gate) [proposed: spec-writer, OD-25].
- If the gate fails in a language, the broken-word rate in that language is exploratory only, and the questions that use it as a primary outcome (Q3a.2, Q3b.1-Q3b.3) cannot decide until the metric is fixed and re-validated. Only re-scoring is needed; no new GPU runs.

### 11.4 The pilot
- 50 items per benchmark and language, large models only, at the cells needed to estimate each primary contrast's variance [proposed scope: spec-writer, OD-12]: E2 primary points and ARs on all four benchmarks; `LL-k4`, `DR-k4`; `V2-k1`, `V2-k4`, `LL-k1` for E3a.
- It measures time per generation (trace mode, and timing mode once built) and the variance of each primary contrast (§2.8 recomputation rule).
- It checks Dream's context fit (tokenizer only, every item, including MGSM-8).
- It checks the LLaDA and Dream quality at 2 and 4 tokens per step [decided]. If the Spanish MGSM accuracy at 2 tokens per step is below the Q2.1 floor, the pilot stops and a human decides; the primary point is decided, so any change is a recorded deviation.
- It also checks: MGSM cap 384 vs 512 (Spanish truncation < 1%); LLaDA EOS suppression for FLORES; for `LL-b32-t0.9`, a possible one-token-per-forward EOS tail [hypothesis from code, `decisions/03` §4].
- Before the pilot, `preregistration.md` with every gate threshold (OD-10, OD-33, OD-40, OD-44; the freeze bundle is OD-69) is approved and frozen, and its commit SHA is recorded in the approval line of `preregistration.md`, the single destination for the SHA [decided: Ciro, 2026-11-02 (`reviews/2026-11-02-spec-claude-review.md` §1, D5)].
- It runs only after the human approves the GPU job (`AGENTS.md`).

---

## 12. Cost and order

### 12.1 Cost model (every number is a hypothesis)

The only base figure is about 37 s per 256-token Dream answer at about one token per step on the L4, from the comment in `src/dllm_planners/bench/plan.py:41-52`, which labels it a hypothesis; the run behind it is not linked [sourced: that file]. The other constants in the same file are extrapolations: LLaDA 25 s, Fast-dLLM v2 7B 45 s at 256 tokens; there is no AR constant ("none was measured, and none is invented") [sourced: `src/dllm_planners/bench/plan.py:13-14`].

| # | Assumption [hypothesis] |
|---|---|
| CM1 | Trace-mode seconds per forward at batch 1: Dream 37/256 = 0.145 s, LLaDA 25/256 = 0.098 s, Fast-dLLM v2 45/256 = 0.176 s, at a reference total length of 60 prompt + 256 canvas tokens (the 60 is a guess for the `es-handwritten-v1` chat prompts). Nemotron diffusion: as Fast-dLLM v2. |
| CM2 | Full-canvas per-forward time scales linearly with prompt + cap. Forwards per item = cap / k. LLaDA prompts are 1.15× the Qwen token counts. |
| CM3 | Block-model per-forward time does not depend on prompt length (prefix cache). Forwards per item = output tokens / TPF + output tokens / 32 (one commit forward per block). TPF at τ = 0.9: 2.5 (Fast-dLLM v2's Fig. 4 labels 2.64 at τ = 0.9, but the legend does not say what the number is, reported by agent). |
| CM4 | AR: 0.060 s per token (Qwen2.5-7B), 0.065 s (Llama-3-8B, Nemotron AR mode): weights 15-17 GB / 300 GB/s ≈ 50-57 ms plus overhead. |
| CM5 | Prompt tokens (mean of the es/en medians, Qwen tokenizer, [planning] in `decisions/04` §2): MGSM-0 103, MMLU 267, FLO 68, IFE 76; MGSM-8 about 1175. |
| CM6 | Output tokens of stopping models: MGSM 250, MMLU 350, FLO 45, IFE 400. |
| CM7 | Timing mode costs as much as trace mode (pessimistic). E3a-2 cells: the cost target is a mean 1/TPF of 0.292 (the mean of 1/k for k = 2, 4, 8) [decided: Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 2); OD-70]. The earlier 0.318 implied by the table (IFEval 103 h = 21.2 h × Σ(1/TPF + 1/32) over the 14 cells, Σ = 4.88) is superseded: at 0.292, Fast-dLLM v2 costs 143 h and LLaDA 49 h (−16 h in total). E3b arms cost 1.2× `co-reveal` (shortfall). |
| CM8 | Q2.4: forced length 512; AR per-token time 0.05 s × (1 + B/32); Fast-dLLM v2 per-forward time × (1 + B/8); LLaDA and Dream time linear in B up to B = 4; 15 batches per point; B up to 64 for the AR and Fast-dLLM v2 (this reproduces the 22 h of the table without Dream) [derived, D1]. Dream's own OOM batch is unknown (OD-85). |

**Sensitivity** [derived; one constant at a time; base tier-1 725 h, before the +8]. The per-forward constants are the spec's (Fast-dLLM v2 0.176, LLaDA 0.098, Dream 0.145 s at about 316 tokens). Fast-dLLM v2 at LLaDA's 0.098 s per forward: about 611 h (−113 h); Fast-dLLM v2 is about 255 h of the 725 (35%). LLaDA ±25%: 689 h / 760 h. Dream ±25%: 683 h / 767 h. Dream's batch sweep up to B ≤ 8 or B ≤ 16 (linear time, OOM batch unknown): 730 h or 739 h (OD-85). F2.3 at 50 items per language instead of 100: 715 h. The ±25% values are illustrative, not measured.
**Bench estimate** [derived]: `bench.py plan` charges a threshold cell one forward per token (`max_new_tokens` steps, `bench/plan.py:247-251`), about 2.5× the TPF model used here. Until measured history exists, its hours for those cells are an upper bound (OD-86).
Calculations: `python -c` in this session; formulas as in the table.

### 12.2 GPU-hours per experiment (L4)

| Block | Cells | Hours [hypothesis] |
|---|---|---|
| E0 | CPU only | 0 |
| Pilot (50 items/benchmark/language) | E2 primary points and ARs; plus E3a pilot cells | ≈ 25 (+ ≈ 8 for the E3a pilot cells) |
| E2 quality: Fast-dLLM v2 τ = 0.9 | 4 benchmarks | 22 |
| E2 quality: LLaDA k = 2, 4 | MGSM, MMLU, FLO | 46 (MMLU alone 32) |
| E2 quality: Dream k = 2, 4, 2 seeds | MGSM, MMLU, FLO | 129 (MMLU alone 89) |
| E2 quality: Qwen2.5-7B AR | 4 benchmarks; × 2 if the two pair routes differ | 18 (35) |
| E2 quality: Llama-3-8B AR | 4 benchmarks (IFEval 8) | 19 |
| **E2 quality subtotal** | | **≈ 234 (252)** |
| E2 Nemotron diffusion + AR (if gate passes) | 4 benchmarks | 42 |
| E2 optional `LL-b32-t0.9` | 3 benchmarks | 24 |
| E2 timing: Q2.3 batch 1 | MGSM and FLORES all items; MMLU and IFEval 100/language; Dream k = 2, 4 (seed 0); AR through HF and through our loop on all four benchmarks | ≈ 80 |
| E2 timing: Q2.9 | MGSM-8 for all pairs, plus largest-batch points (0-shot reuses Q2.3) | ≈ 28 |
| E2 timing: Q2.4 | 2 languages × 1 bucket (MGSM); Fast-dLLM v2 cache on and off, LLaDA, Dream (B ≤ 4 at the LLaDA rule), two ARs | ≈ 27 (≈ 54 with the FLORES bucket; the bucket's cost is carried over from the earlier doubling [hypothesis]) |
| E2 timing: Q2.6 | 20 items/language/path | ≈ 5 |
| E2 timing: F2.3 forced lengths 128/256/512 (batch 1) | MGSM-0 prompts, 100 items per language, five timed models (Fast-dLLM v2; LLaDA k = 2; Dream k = 2; Qwen and Llama, HF timing); the L = 512 point overlaps Q2.4's batch 1 and is not subtracted (conservative) [decided: Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 11); OD-84; a cut option, §12.2] | ≈ 19.5 (≈ 10 at 50 items per language) |
| **E2 timing subtotal** | | **≈ 159** (Q2.3 80.0 + Q2.9 28 + Q2.4 26.6 + Q2.6 5 + F2.3 19.5 = 159.1; ≈ 186 with the FLORES bucket) |
| E3a-1 tier 1: Fast-dLLM v2 k = 1, 2, 4, 8; LLaDA k = 1, 8 | MGSM, FLO (+ IFE for v2) | 63 + 21 = 84 |
| E3a-1 tier 2: Dream k = 1, 8 (2 seeds); Nemotron k = 1-8 | | 60 + 63 |
| E3a-2: Fast-dLLM v2, 14 planner cells, at the 0.292 cost target | MGSM, FLO, IFE (IFE 96 of it) | 143 |
| E3a-2: LLaDA, 9 planner cells (49 h, inside the 192 h; status: deferred to the cut discussion (OD-46); cut X2 removes it) | MGSM, FLO, at the 0.292 target | 49 |
| E3b tier 1 (Spanish): 4 new arms × Fast-dLLM v2 and LLaDA | guards | 30 |
| E3b English arms (Q3b.3, tier 2) | | 29 |
| **Tier-1 total** (pilot, E2 quality, E2 timing, E3a-1 tier 1, E3a-2 v2 + LLaDA at the 0.292 target, E3b tier 1; no Nemotron, no optional point): 25 + 234.4 + 159.1 + 84.3 + 192.0 + 30 = 724.8 ≈ 725 (base); + 8 for the E3a pilot cells = 733 (732.8); with the FLORES+ bucket (+27) and Qwen's second route (+18) = 778 (777.8) | | **≈ 733-778** |
| Tier 2 and gated additions | Dream E3, Nemotron E2 and E3a, E3b English | ≈ 220 more |

The team's budget is about 260-280 L4-hours [hypothesis: credit arithmetic, `decisions/01` §6]. The tier-1 total is about 2.6-2.8× that. Per the instructions, no decided item is dropped here. Cut options, each with its cost and its consequence per question, are in `open-decisions.md` §4, including the open option of running quality-only grids on a faster GPU. Among them: F2.3 forced-length timing, about 19.5 h at 100 items per language (OD-84). Deferred to the cut discussion, with no new runs now: the union stop-set run for `QW-ar` (OD-17), the continuous-batching AR curve (OD-80), where the Dream sweep stops (OD-85), and the cut list X1–X20 (`open-decisions.md` §4).

### 12.3 Run order [decided: E0 → E2 → E3a → E3b] and priority order [decided: Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 1)]

Priority (cut from the bottom after the pilot recomputes the hours with `bench.py plan`):
1. E0 and the pilot.
2. E2 quality: Q2.1, Q2.2.
3. E3a-1 and the Q3a.3 exposure gate.
4. E3b tier-1 arms where the gates pass.
5. E3a-2 on Fast-dLLM v2, then LLaDA.
6. E2 timing (Q2.3, Q2.4 including Dream's sweep, Q2.6, Q2.9) once timing mode and batching exist.
7. Tier 2.

Calendar order within that [proposed: spec-writer]: E0 (CPU) and the human steps (dataset freeze, Nemotron gate, validation labelling) in parallel; then the pilot; then the E2 quality and E3a-1 grid; then E3b; E2 timing runs as soon as WP-F and WP-D exist, on an exclusive L4.

### 12.4 Results that make later runs unnecessary [agent's call, `decisions/01` §6]

| Result | Runs it makes unnecessary | Hours saved [hypothesis] |
|---|---|---|
| Q2.1 floor gate fails for a model and benchmark | that model's E3a/E3b cells on that benchmark | up to that model's E3 share |
| Q3a.3 exposure below the threshold for a model | that model's E3b | 11-18 per model (tier 1) |
| Q3a.1 and Q3a.2 both "No" | E3b loses its Spanish motivation; it runs only as a generic anti-adjacency study, or not (human decision) | up to 59 |
| Q2.6 "overhead-bound" for a dLLM path | no speed claims for it until the loop is optimized; the remaining timing runs for that model can wait | part of the timing block |
| Nemotron gate fails | Q2.8 and Nemotron's E0, E2, E3a cells | ≈ 105 |
| Broken-word validation fails in a language | none (re-scoring only), but Q3a.2 and Q3b.1-Q3b.3 cannot decide until fixed | 0 |
| Pilot: LLaDA or Dream below the floor at 2 tokens per step | human decision; possibly that model's E2 and E3 | — |

---

## 13. Human steps

Each needs a named owner. The "who" fields are empty on purpose.

| # | Step | Who |
|---|---|---|
| H1 | Freeze the datasets at the revisions in §8.3 and commit the converted files' sha256. FLORES+ needs gated access requested on HF. | |
| H2 | Pin the model revisions: confirm the five in `configs/models.yaml`; pin Nemotron-Labs-Diffusion-8B (and the 3B if used for the gate). | |
| H3 | Approve each model download over 2 GB (Nemotron 8B about 17 GB; any model not yet cached) and every GPU job (pilot, each grid, timing runs) (`AGENTS.md`: ask first; the GPU is shared). | |
| H4 | Run the Nemotron GPU smoke and parity test (§11.2). | |
| H5 | Label the broken-word validation sheet in Spanish (about 100 flagged + 400-800 random unflagged multi-token words). | |
| H6 | Label the same sheet in English. | |
| H7 | Double-label 100 words per language (a second student) for Cohen's kappa. | |
| H8 | Check a sample of the numbers and claims taken from papers and agent notes (`paper-numbers-check.md`), filling its "checked by" and "result" columns. | |
| H9 | Approve every [proposed] threshold and default before the pilot (`reviews/2026-11-02-spec-claude-review.md` §1, D5); the planning values in §2.8 are recomputed after it: E3 floor, exposure threshold, GPU-share bar, "large fertility difference", SDE definition, outcome precedence, and every OD-n marked [proposed]. | |
| H10 | Confirm the reading of the near-conflicts in `open-decisions.md` §1. Done by the approval of 2026-11-02; the Dream batch-sweep conflict was resolved by Ciro (`reviews/2026-11-02-spec-claude-review.md` §1, D1); no `CONFLICT-n` remains open. | |
| H11 | Add issue #12's batching hypothesis for `threshold` (stragglers) to `vault/50-maps/open-questions.md`, or drop it with a reason. | |
| H12 | Review the results CSV columns (`results-schema.md`) before code depends on them; it is a shared contract (`AGENTS.md`). | |
| H13 | Agree names for the two new grouping controls and decide whether that needs an ADR (only a human creates ADRs). | |
| H14 | Decide whether H-001's main contrast moves to Q3a.2 and Q3b.1 (§14). | |
| H15 | Decide the budget cuts (`open-decisions.md` §4) after the pilot timings. | |
| H16 | Own the issue #13 dataset survey (open team dependency). | |
| H17 | Redact the committed trace of this run (global CLAUDE.md, email) as `specs/comparison_experiment/README.md` describes. | |

---

## 14. Relation to H-001

- H-001 says that committing several tokens per step joins pieces of a word predicted independently, producing broken words [hypothesis, `vault/20-hypotheses/H-001-co-reveal-broken-words.md`, status draft]. Its draft preregistration uses `datasets/es-handwritten-v1.jsonl` (50 Spanish prompts; author: Claude Code, not a human annotator and not a benchmark, per issue #14; the source field is OD-92) with no English control, and its decision rule is pending Ciro's approval [sourced: the H-001 note].
- If the change is approved, H-001's main contrast moves to **Q3a.2** (does the broken-word rate rise more with k in Spanish than in English, on standard benchmarks, against each language's k = 1) and **Q3b.1** (does `one-per-word` reduce broken words vs `co-reveal`), with an English control.
- Whether that happens, and whether `datasets/es-handwritten-v1.jsonl` becomes exploratory, is open [pending, `decisions/01` §6; OD-7].
- Differences to keep in mind: H-001's draft compares against the lowest-parallelism cell of the same model, which is close to E3a's k = 1; its metric was `broken_words@1` (Spanish only, pyspellchecker), while this spec uses the Hunspell-based metric in both languages.

---

## 15. Literature comparability (issue #13)

- **Open dependency.** The issue #13 survey (one CSV row per paper × checkpoint × dataset) is a team task and an open dependency of this spec [decided text, `decisions/04` §6; OD-8].
- **Overlap** (reported by agent, unverified): planner papers evaluate GSM8K, MATH, HumanEval, MBPP and IFEval in English; our MGSM-en is a GSM8K subset (96 of its first 100 questions match GSM8K test rows exactly, [planning] in `decisions/04` §4); IFEval is the same benchmark; LLaDA and Dream also report MMLU-Pro.
- **"No paper does X" statements are hypotheses.** Each with the search behind it:

| Statement | Search behind it |
|---|---|
| Of the 84 PDFs in the folder, only one evaluates in Spanish: Fayyaz et al. 2610.25835 (DiffusionGemma, 25 languages incl. Spanish) | My keyword count in this session: `pdftotext <pdf> - \| grep -c -i spanish` on all 84 PDFs. Two contain the string: 2610.25835 (4 hits; Spanish as an evaluated language) and 2603.12996 DAPD (4 hits; an English example question about the Spanish Civil War). The search misses papers that write "es" or language codes only. |
| No paper in the folder crosses prompt length with language | A keyword search over the 84 extractions by an agent (`decisions/04` §7); "not airtight" per that note. |
| No paper compares planners in Spanish; only Entropy-Valley (2608.22274) compares planners outside English, in en-zh translation | Non-systematic searches by research subagents, 2026-10-31 (experiment-spec research note §4, §7). My keyword count above is consistent with it. |
| No paper reports L4 timing | Agent audit (`decisions/04` §7 "What stays new"); not searched by me. |
| No batched dLLM-vs-AR measurement on a Spanish task; no paper measures the batch-wait cost of a threshold planner | `literature/README.md` §6, from the block D manifest search (agent). |
| No paper links tokenizer fertility to non-existent words in generated text | Non-systematic subagent search (experiment-spec research note §3). |

---

## 16. Out of scope

- The issue #14 "next week" questions: an agent that improves another agent's planner for a specific task, and extracting every claim made for these models to check which carry over between English and Spanish.
- Optimized serving engines (vLLM, SGLang) and speculative decoding as AR baselines [decided, Q2.7].
- Energy [decided].
- Porting the Fast-dLLM v1 KV cache to LLaDA and Dream is out of scope [decided: Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 18 (b)); `decisions/03` §2; OD-77].
- Training-based planners; remasking (backlog, Q3b.4).
- The Haiku translation ablation of issue #14 (not in the decided design; OD-60).

---

## 17. Risks and known confounds

| Risk or confound | Control, or stated limitation |
|---|---|
| **Post-training differences inside each pair.** Fast-dLLM v2 converts Qwen2.5-Instruct with the LLaMA-Nemotron post-training dataset [sourced: 2509.26328 §4.1, read in the PDF]; their control "Qwen2.5-7B-Nemo-FT" is a row of a results table in §4.2 [sourced, read in the PDF]; Dream is the same base with different post-training; LLaDA is trained from scratch with its own tokenizer [reported by agent, unverified] | dLLM-AR contrasts measure conversion + post-training + decoding, not "diffusion" alone [hypothesis]. Only Q2.8 (same weights) isolates the paradigm. The es-en DiD removes language-independent parts of the difference [hypothesis]. |
| **The Llama-3 card states English as its intended use** and lists other languages as out of scope; the Llama 3.1 card lists Spanish [reported by agent from the model cards, unverified] | Kept as the LLaDA paper's own comparison [decided: Ciro, 2026-11-02]. A Spanish-weak AR would make the LLaDA pair's es-en DiD look better for the dLLM [hypothesis]; the LLaDA/Llama rows carry this caveat in every table. |
| **Dream is sampled while the AR models are greedy** | Two seeds, common random numbers, seed-averaged item scores; the CI covers item variance only (seeds are fixed effects). Dream comparisons carry the caveat. |
| **GSM8K / MGSM-en contamination.** GSM1k (2405.00332, App. F) reports 75.2 on GSM8K vs 69.0 on GSM1k for Llama-3-8B-Instruct [reported by agent via a WebFetch summary, not in the folder, unverified]; no direct evidence for Qwen2.5 | Contamination would mostly shift the English level; es-en and dLLM-AR differences partly absorb it [hypothesis]. MGSM is descriptive in Q2.1 anyway. |
| **IFEval_es is not fully parallel to IFEval**: in 18 of 31 `response_language` instructions the requested language differs; 64 instruction lists differ; words are counted with spaCy in es and nltk in en [reported by agent, [planning], unverified] | Prompt-level pairing holds; instruction-level pairing is partial. The es-en contrast is reported with and without `language:*` and `length_constraints:*` instructions [decided]. |
| **FLORES flips the input language** | The es/en condition is the output language; every FLORES es-en contrast also changes the input language and the reference. Stated in every FLORES row. |
| **LLaDA and Dream have no KV cache in our harness** | Their timing is the uncached cost [decided text]; papers that time LLaDA with Fast-dLLM caches are not comparable. FLOPs and NFE are reported next to seconds. |
| **Timing is specific to the L4** | The L4's lower bandwidth puts its ridge point near 403 FLOP/B vs about 153 on an A100 [hypothesis: spec-sheet arithmetic reported by agent], so absolute numbers do not transfer to other GPUs. Every row records the GPU. |
| **The FLORES cap of 128 tokens is below the 320 tokens that the serving paper says understate latency variance** (2608.23807, as cited in issue #12: "benchmarks with short generation budgets (< 320 tokens) understate serving variance" [sourced: 2608.23807 abstract, read in the PDF; the 320 is its GSM8K average output length, §III-D]) | FLORES timing variance is likely understated [hypothesis]; FLORES p95 latencies are labelled. MGSM (cap 512) and the Q2.4 forced length 512 are above that length. |
| MMLU-ProX was machine-translated by its authors (LLM + expert review) [reported by agent] | Stated caveat; MMLU-ProX es-en differences may include translation artifacts [hypothesis]. |
| LLaDA EOS suppression is off for MMLU-ProX [decided], but with CoT outputs pure diffusion may give "extremely short generations" (the LLaDA paper's reason for suppression, App. B.4 [sourced: 2502.09992 App. B.4, read in the PDF]) | The pilot reports the share of very short MMLU-ProX outputs; a change would be a recorded deviation (OD-18). |
| Adaptive count rules under LLaDA's pure diffusion: Fast-dLLM threshold at block length 256 peaks at 38.7% on GSM8K (at 32 forward passes), while random unmasking reaches 39.8% at 32 passes and 51.6% at 256 [sourced: 2512.09106 Table 4, read by raw text extraction, page 39] | `threshold` is not run on LLaDA [decided]; `factor` and EB-Sampler under pure diffusion carry the same risk; E3a-2 reports it. |
| Fast-dLLM v2's τ = 0.9 scores are not comparable to its paper's Table 1, which uses threshold 1 ("Parallel decoding disabled (threshold = 1)") [sourced: 2509.26328 App. A.4, read in the PDF] | Stated in every comparison with published numbers. |
| The AR quality comes from our loop, the AR timing from HF `generate` (OD-16) | Parity of the two greedy paths is shown only on small models [measured: `vault/30-experiments/2026-10-28-ar-laptop-smoke.md`]; a 7B/8B parity check on a few items is part of the pilot [proposed]. |
| Cost estimates rest on one unlinked 37 s figure | Every hour figure is a hypothesis; the pilot remeasures; cuts are decided after it. |
| The same agent family designs and validates (issue #14) | Human labels gate the broken-word metric; human checks of paper numbers (H8); this spec is not human-reviewed. |
| **Faster-GPU numerics.** If quality grids run on a faster GPU (open until pilot timings exist, §7), bf16 numerics can differ across GPUs and greedy outputs can change [hypothesis; `decisions/04` §3 D]. | Every contrast runs on one GPU type; `gpu_name` is recorded in every row; timing stays on one L4 (§7, §9). |
| **Chat-template mismatch.** LLaDA and Llama-3 use different tokenizers and templates (`own-template`). On the `dllm-ids` route the AR also reads the default system prompt that the Qwen2.5 template injects, which its own template would not add [sourced: `ARCHITECTURE.md` line 99, "Known gap"]. | Same prompt text and cap on both sides; the Qwen AR route per pair is open (OD-17); the system prompt the AR reads is recorded per run; a change of route is a recorded deviation. |
| **Step budget differs between the paradigms.** The AR takes one forward per token and stops at EOS; LLaDA and Dream take cap / k forwards and never stop early; threshold models take a text-dependent number [sourced: `runs/profiles.py:329`, Dream `early_exit=False`; LLaDA App. B.6]. | Same cap; output cut at the first end-of-text token; cost reported as forwards, FLOPs and seconds per item and per word (§2.6, §7); Q2.4 forces the output length for both sides. |
| Nemotron's Spanish ability is not reported in its paper: a keyword search of 2607.05722 (`pdftotext -layout`, case-insensitive) finds no "Spanish"; "multilingual" appears only as a speed-benchmark category [measured: this session; a keyword search, not a full read] | Q2.8 compares modes within Nemotron, so a weak Spanish level affects both modes [hypothesis]. |

---

## Appendix A. Papers in `literature/pdfs/` with arXiv versions

Version = the arXiv stamp on page 1 of the local PDF [sourced: `pdftotext -l 1`, this session]. Titles are in `literature/README.md` §4.

| arXiv id | Version | arXiv id | Version | arXiv id | Version |
|---|---|---|---|---|---|
| 2211.17192 | v2 | 2510.04767 | v2 | 2608.22646 | v1 |
| 2302.01318 | v1 | 2510.05725 | v2 | 2608.23554 | v1 |
| 2401.10774 | v3 | 2510.08666 | v3 | 2608.23807 | v1 |
| 2406.07524 | v2 | 2510.18480 | v3 | 2608.25505 | v2 |
| 2502.03540 | v5 | 2511.05563 | v1 | 2608.26574 | v1 |
| 2502.09992 | v3 | 2511.08923 | v1 | 2609.04010 | v1 |
| 2503.00307 | v4 | 2512.09106 | v4 | 2609.20751 | v1 |
| 2503.01840 | v3 | 2512.21446 | v2 | 2609.26249 | v1 |
| 2503.09573 | v3 | 2601.23278 | v2 | 2609.26796 | v1 |
| 2505.15781 | v1 | 2602.06036 | v2 | 2609.33355 | v1 |
| 2505.19223 | v2 | 2603.00045 | v3 | 2609.33887 | v1 |
| 2505.22618 | v3 | 2603.05454 | v1 | 2609.34509 | v1 |
| 2505.24857 | v1 | 2603.12996 | v2 | 2609.36452 | v1 |
| 2506.00413 | v2 | 2603.22248 | v1 | 2610.00499 | v1 |
| 2506.06295 | v3 | 2607.01775 | v1 | 2610.05125 | v1 |
| 2506.19037 | v5 | 2607.05722 | v1 | 2610.08833 | v1 |
| 2508.09192 | v1 | 2607.08930 | v1 | 2610.16516 | v1 |
| 2508.15487 | v1 | 2607.12829 | v1 | 2610.17266 | v1 |
| 2508.19982 | v5 | 2607.15200 | v1 | 2610.17590 | v1 |
| 2509.22738 | v3 | 2607.24306 | v1 | 2610.17917 | v1 |
| 2509.25188 | v2 | 2607.27386 | v1 | 2610.19510 | v1 |
| 2509.26328 | v1 | 2607.28166 | v3 | 2610.19855 | v1 |
| 2510.04146 | v2 | 2608.00146 | v1 | 2610.22099 | v1 |
| 2610.22543 | v2 | 2608.05687 | v2 | 2610.24795 | v1 |
| 2610.25835 | v1 | 2608.11742 | v2 | 2610.26040 | v1 |
| 2610.28559 | v1 | 2608.13520 | v1 | 2610.29255 | v1 |
| 2610.30744 | v1 | 2608.22274 | v1 | 2610.31120 | v1 |
| 2610.31576 | v1 | 2610.33391 | v1 | 2610.35804 | v1 |

84 entries.
