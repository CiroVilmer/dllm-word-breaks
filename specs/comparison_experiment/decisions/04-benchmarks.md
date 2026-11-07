# Comparison experiment: benchmark protocol (decision point 4)

> Orchestrator phase of issue #14; follows files 01–03.
>
> - **Created:** 2026-11-02 by Claude Code.
> - **Evidence:** a read-only subagent (Opus, medium effort), 2026-11-02. Token counts are planning estimates from tokenizer files only, labeled [planning], not experiment results. Scripts are in the session scratchpad.
> - **Review:** not human-reviewed.
> - **Status:** the benchmark list was accepted by Ciro on 2026-10-31. Each item carries its own label; §8 records the decisions taken on 2026-11-02.

## 1. Context limits that bind

| Model | Limit | Source |
|---|---|---|
| Dream-v0-Instruct-7B | **2048 tokens, input + output** (config says 131072) | Dream README L82 |
| LLaDA-8B-Instruct | 4096 | `config.json` `max_sequence_length` |
| Llama-3-8B-Instruct | 8192 | model card |
| Fast-dLLM v2 7B, Qwen2.5-7B-Instruct | 32768 | `config.json` |
| Nemotron-Labs-Diffusion-8B | 262144 | `config.json` |

## 2. Protocol per benchmark

**Cost model for full-canvas models** (LLaDA, Dream), relative to MGSM 0-shot at cap 256: cap × (mean prompt + cap) [hypothesis]. These models recompute prompt + canvas on every forward. The block models (Fast-dLLM v2, Nemotron) and the AR models stop at EOS, so the cap barely affects their cost. Within each dLLM–AR pair the cap is shared.

| | MGSM native CoT | IFEval / IFEval_es | MMLU-ProX-Lite | FLORES+ devtest |
|---|---|---|---|---|
| lm-eval 0.4.13 default | 0-shot, 256 tokens | 0-shot, 1280 | 5-shot CoT, 2048 | 0-shot, "English sentence: {src}\nSpanish sentence:", stop at `\n`; uses `facebook/flores`, reports chrF (not ++) |
| Authors | Dream 0-shot chat 256; Fast-dLLM v2 0-shot chat; LLaDA 512 | Dream 1280 chat; LLaDA 1.5: 256 | Dream 4-shot, 128; LLaDA 256 | — |
| Prompt tokens, Qwen tokenizer, es / en (median) [planning] | 112 / 94 | 82 / 70 | 0-shot 293 / 241; 5-shot 1672 / 1335 | 61 / 74 |
| Context problem | none | none | **5-shot overflows Dream in 40% (es) / 15% (en) of items even at cap 256** | none |
| Cost, full canvas [planning] | 3.4 at cap 512 | 7.1 at 512; **41 at 1280** | 0-shot: 11 at 512 | 1.06 (all 1012 sentences × 2 directions, cap 128) |
| **Proposal** | 0-shot, chat template, cap 512 (the pilot may lower it to 384 if Spanish truncation stays < 1%) | Block models and AR: cap 1280. Full-canvas models: **not run for now** [decided, A] | **0-shot CoT, chat template, cap 512**. A deviation from lm-eval's 5-shot, recorded as such | All 1012 sentences, both directions, 0-shot, chat template, cap 128, output cut at the first newline. chrF++ on FLORES+ is a deliberate divergence from lm-eval |

**Output-length evidence [planning]:**
- **MGSM.** The 8 human CoT exemplars give es/en token ratios of 1.13 (Qwen), 1.33 (LLaDA) and 1.08 (Nemotron).
- **MMLU-ProX validation CoT.** es/en ratios: 1.25 (Qwen), 1.49 (LLaDA), 1.16 (Nemotron). 4.3% of Spanish CoTs exceed 256 tokens and 1.4% exceed 512.
- **FLORES.** Tokens per word on the references: Qwen 1.26 en / 1.61 es; LLaDA 1.26 / 1.92; Nemotron 1.27 / 1.41. [Erratum 2026-11-02, spec review: these are planning estimates by a subagent. The internal document `ref-main-idea` (§2.2, Table 1) reports LLaDA at 1.073 en / 1.771 es on FLORES-200 devtest, with alphabetic words mapped through character offsets (`vault/10-research/concepts/fertility.md`). Neither figure was measured by this repo; Q0.1 re-measures.] For LLaDA Spanish, 0.20% of references exceed 128 tokens. The LLaDA tokenizer is the one that drives the shared caps.

**IFEval length items.** 34 of the 541 prompts require "at least N words" (N up to 1200). The number that cannot be satisfied at each cap [planning]:

| Cap | LLaDA es | Qwen es | Any English |
|---|---|---|---|
| 512 | 25 | 18 | 11 |
| 1280 | 6 | 6 | 1 |

## 3. Decisions for Ciro

- **A. IFEval for LLaDA and Dream:**
  - (a) Cap 1280: about 41× an MGSM cell, unaffordable.
  - (b) Cap 512, with the 34 word-minimum items dropped in both languages (a recorded deviation).
  - (c) No IFEval for full-canvas models: IFEval runs only on the block models and the AR models.
  - **Decided: (c)** [decided: Ciro, 2026-11-02]: no IFEval for LLaDA and Dream for now. It may be rerun later. If it is, the middle ground discussed was about 200 fixed prompts without the word-minimum items, cap 512, at LLaDA's operating point only, sized after the pilot timing.
  - **Agent's recommendation was also (c).** Even at cap 512, one IFEval cell is about 22–37 L4-hours per full-canvas model [hypothesis]. LLaDA's E3 guard then uses MGSM and FLORES.
- **B. MMLU-ProX:** 0-shot CoT at cap 512 instead of lm-eval's 5-shot at cap 2048.
  - Recommended: 5-shot does not fit Dream's context, and 2048 is about 190× an MGSM cell on full-canvas models.
  - For full-canvas models, consider a fixed random subsample (e.g. 300 items per language), stating the larger smallest-detectable effect.
- **C. FLORES:** run the full devtest (1012) in both directions. It is about as cheap as one MGSM cell. No source was found on chrF++ stability vs n.
- **D. Quality runs vs timing runs on different GPUs** [hypothesis, agent's proposal]:
  - **Quality and forward-pass counts:** do not depend on GPU speed, so the large quality grids could run on a faster GPU if credits allow.
  - **Timing:** every timing comparison stays on one L4, as decided.
  - **Caveat:** bf16 numerics can differ slightly across GPUs, and greedy outputs could change. The GPU is recorded in every manifest.

## 4. Freezing (HF API, 2026-11-02)

| Dataset | Revision SHA | License | Gated | Splits |
|---|---|---|---|---|
| `juletxara/mgsm` | `b2f13d426afe3be8d69a7e739b36724db8b66bbc` | cc-by-sa-4.0 | no | train 8 / test 250 per language |
| `google/IFEval` | `966cd89545d6b6acfd7638bc708b98261ca58e84` | apache-2.0 | no | `train` 541 |
| `BSC-LT/IFEval_es` | `9d595fc42ac6df86998633aaa79c2ab17dfb1851` | cc-by-4.0 | no | `test` 541 |
| `li-lab/MMLU-ProX-Lite` | `e82aafb9460529687d3c7e51b401d8dd1dd309dd` | MIT (per the MMLU-ProX card) | no | test 588 / validation 70 |
| `openlanguagedata/flores_plus` | `1147e2dc59f37fbb5c22fd8478770de02cd399f9` | cc-by-sa-4.0 | **auto (a human must request access)** | unknown until access is granted |

**Parallelism checks [planning]:**
- **MMLU-ProX-Lite:** es/en match on ids, category and answer for all 588 items.
- **IFEval:**
  - all 541 keys match;
  - 64 instruction lists differ between es and en;
  - 18 of 31 `response_language` targets differ.

  Prompt-level pairing holds; instruction-level pairing is partial.
- **MGSM-en:** 96 of its first 100 questions match GSM8K test rows exactly.

## 5. Contamination

- **Llama-3-8B-Instruct.** GSM1k (arXiv 2405.00332, App. F) reports 75.2 on GSM8K vs 69.0 on GSM1k for this model. [sourced via WebFetch summary only; to be read directly]
- **Qwen2.5:** no direct evidence found.
- **Effect on the paired design** [hypothesis]: contamination mostly shifts the English level, and the es−en and dLLM−AR differences partly absorb it. Fast-dLLM v2 and Dream share their Qwen2.5 lineage with their AR partner.
- **Spec caveat:** the spec states it.

## 6. Literature comparability (issue #13)

- **Planner papers** evaluate GSM8K, MATH, HumanEval, MBPP and IFEval, in English only.
- **Overlap:** our MGSM-en is a GSM8K subset, and IFEval is the same benchmark. LLaDA and Dream also report MMLU-Pro.
- **The #13 survey** (CSV per paper × checkpoint × dataset) remains a team task and an open dependency of the spec.

## 7. Short vs long prompt condition (proposed after Ciro's request, 2026-11-02)

> Evidence: a read-only subagent, 2026-11-02, not human-reviewed.

### What the literature already shows [sourced, via subagent]

**Kim et al. 2510.04146** (Lp 128 vs 2k, synthetic or unstated):
- Full-canvas LLaDA latency jumps with the long prompt (Lg = 128: ~10 s → ~29 s), while LLaMA-3 barely moves (~3.7 s → 4.3 s) (Fig. 1).
- No quality is reported at the long prompt.

**Peng et al. 2510.18480** (GSM8K 0-shot ~40 tokens vs 5-shot ~920 tokens, real prompts):
- Throughput falls ~10% for AR and block models, and ~50–75% for LLaDA (§5.1.1).
- Fast-dLLM v2 beats AR only up to batch 2 with the 5-shot prompt, vs batch 4 at 0-shot (§5.3.2).
- No quality per prompt length.

**Fast-dLLM, dKV-Cache, dLLM-Cache and Flash-dLLM:** few-shot prompts as the "long prefill" for cache studies, with quality reported.

**No paper in the folder crosses prompt length with language.** That rests on a keyword search over all 84 extractions, so the negative is not airtight. Fayyaz 2610.25835 studies fertility on the output side only.

### Proposal [decided: Ciro, 2026-11-02: added]

**Condition:** MGSM 8-shot native CoT vs 0-shot, in es and en, with real exemplars and quality scored.

**Why it adds something new** [hypothesis, planning arithmetic]:
- At 0-shot the es/en prompt-length difference barely changes full-canvas cost: ≈ 1.03×.
- At 8-shot the Spanish exemplars are longer: 1.13× (Qwen), 1.33× (LLaDA). The es/en full-canvas cost ratio becomes ≈ 1.09 (Qwen) and ≈ 1.22 (LLaDA).

**New question Q2.9:** on MGSM at batch 1, does the per-problem wall-clock ratio LLaDA-8B-Instruct / Llama-3-8B-Instruct grow more from 0-shot to 8-shot in Spanish than in English?
- LLaDA runs at its primary point, 2 tokens per step, with cap 512 (consistency fix 2026-11-02: first written as 1 token per step, before E2 dropped those runs).
- **Secondary:**
  - the same interaction for Dream vs Qwen2.5-7B and Fast-dLLM v2 vs Qwen2.5-7B (expected near zero for block and AR models);
  - MGSM accuracy, 8-shot vs 0-shot, per language.

**Scope:**
- **Block and AR models:** all 250 items × 2 languages.
- **LLaDA and Dream:** a fixed 100-item subsample per language (as Peng), for timing and quality.
- **Batch:** B = 1, plus one largest-batch point for the block and AR models.

**Extra cost** [hypothesis]: full-canvas forwards grow with prompt + cap, so roughly 2.8–3.5× a 0-shot cell on the subsample. Block and AR models prefill once, so about 1.1–1.2×.

**Context check:** Dream at 8-shot Spanish is about 1250 + 512 tokens, under its 2048 limit but close. Overflow is checked per item in the pilot.

### Redundancy cuts proposed alongside [REJECTED by Ciro, 2026-11-02]

Ciro's reason: he wants these kept, because nobody has tested them in depth in Spanish. So E2 keeps:
- the LLaDA and Dream batch sweeps (B from 1 until OOM on the L4);
- the prefill/decode split;
- roofline and arithmetic intensity.

For full-canvas models, which have no separate prefill, the split is reported as "not applicable" and total time is shown. The proposed cuts were:

- **No batch sweep beyond B = 1 + the largest batch that fits for LLaDA and Dream.** Peng shows full-canvas throughput is flat in batch, and Kim shows it hits OOM early.
- **Prefill/decode split only for AR and block models.** Full-canvas models have no separate prefill (Kim §3.2).
- **Roofline / arithmetic intensity as derived columns,** not headline results.
- **No English-only synthetic length sweeps.**

### What stays new in E2 [hypothesis, from the audit]

- The Spanish vs English axis on every metric.
- Per-word normalization.
- The planner sweep under the language contrast.
- L4 timing (no paper in the folder reports L4).
- A forced-length batch sweep of Fast-dLLM v2 vs Qwen2.5-7B on the L4, next to two published results that differ in pair and hardware: Fast-dLLM v2's own sweep (vs Qwen2.5-7B on A100/H100, §4.2, Fig. 5) and Peng et al. (Fast-dLLM v2 7B vs LLaMA-3.1-8B-Instruct on an A800 in FP16, §4.2.3). [Erratum 2026-11-02, spec review: this line first said both papers used "the same pair", which is false; our run does not settle their disagreement directly.]

## 8. Decisions recorded 2026-11-02

After the agent's question listing the open protocol items, Ciro answered "Agreguemos ambas cosas. Sigamos". The agent read that as approving the items below.

**Confirmed explicitly** [decided: Ciro, 2026-11-02, spec session]: asked whether these items are decided, Ciro answered "lo que recomiendes"; the agent recommended confirming all five as written, so they stand as decided.

- MGSM: 0-shot, chat template, cap 512 (the pilot may lower it to 384) [decided].
- MMLU-ProX-Lite: 0-shot CoT, chat template, cap 512; a recorded deviation from lm-eval's 5-shot [decided].
- FLORES+: full devtest (1012), both directions, cap 128, cut at the first newline [decided].
- Running quality grids on a faster GPU: left open until pilot timings exist [decided: open].
- Short vs long prompt condition (§7) added. E2's batch sweeps, prefill/decode split and roofline are kept [decided].
