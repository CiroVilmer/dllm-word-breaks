# Comparison experiment: metrics per experiment (decision point 2)

> Orchestrator phase of issue #14. It follows `01-experiments-and-questions.md`.
>
> - **Created:** 2026-11-02 by Claude Code.
> - **Research:** `vault/10-research/investigations/2026-11-02-comparison-metrics.md` and `vault/10-research/investigations/2026-10-31-experiment-spec-research.md`.
> - **Status labels:** same as file 01.
> - **Decision [decided: Ciro, 2026-11-02]:** Ciro approved this metric set, with these choices:
>   1. MGSM: `flexible-extract` primary, `strict-match` secondary (agent's recommendation).
>   2. Broken-word lexicon: Hunspell via `spylls` + wordfreq.
>   3. Grammar (LanguageTool GRAMMAR + CONFUSED_WORDS per 100 words) as a secondary metric, within-language only [decided: Ciro, 2026-11-02].
>   4. Energy: out of scope.
>   5. Scoring with an lm-eval "replay" model [decided: Ciro, 2026-11-02; to be tested later, with the re-implementation fallback].
>   6. New dependencies approved: lm-eval 0.4.13, sacrebleu 2.6.0, spaCy + `es_core_news_sm`, `spylls` + Hunspell dictionaries, fastText + `lid.176`, `language-tool-python` (Java ≥ 17 on the VM).
>   7. Margins δ as in §3.

## 1. Metrics shared by every experiment

### 1.1 Task quality (per benchmark)

Scoring follows lm-evaluation-harness v0.4.13 task definitions, reused on our own generations.

| Benchmark | Primary | Secondary | Per-item unit | Notes |
|---|---|---|---|---|
| MGSM native CoT (es, en; 250) | exact match, `flexible-extract` (last number) | `strict-match` ("La respuesta es N" / "The answer is N") | 0/1 | Strict probably collapses with a chat template and 0 shots. Gold answers are integers. Report the extraction-failure rate per language. |
| IFEval (en) / IFEval_es (541; block-diffusion and AR models only, see 04 decision A) | prompt-level strict accuracy | instruction-level strict; prompt- and instruction-level loose | prompt 0/1; instruction-level recomputed as a pooled ratio | Not fully parallel: in 18 of 31 `response_language` instructions the requested language differs, and words are counted with spaCy in es vs nltk in en. Report the es–en contrast with and without `language:*` and `length_constraints:*` instructions. Seed `langdetect`. |
| MMLU-ProX-Lite (es, en; **588** test items each) | accuracy with the lm-eval regex | accuracy with a case-insensitive regex that is symmetric across languages | 0/1 | The lm-eval regex is stricter in Spanish ("La" capitalised, no flags). Log the extraction-miss rate per language. |
| FLORES+ devtest (en→es, es→en) | corpus chrF++ (sacrebleu `CHRF(word_order=2)`), with its signature reported | — | per-sentence sufficient statistics | Bootstrap by resampling sentences and recomputing corpus chrF++; sacrebleu `--paired-bs` for dLLM vs AR within a direction. es vs en changes the target language and reference, so that contrast carries a stated caveat. |

Before scoring, every output is cut at the first end-of-text token, the same way for dLLM and AR.

### 1.2 Language and form

- **Language fidelity.** Line-level pass rate from the Language Confusion Benchmark (2406.20052 §2.2, using its `compute_metrics.py` settings: fastText `lid.176`, lines of at least 5 words, score threshold 0.3).
  - Numbers, operators and LaTeX are stripped first; LCB itself excluded math prompts.
  - Reported per response and per line.
- **Broken-word rate.** Broken words per 100 scored words, reported over all words and over multi-token words, per language. A word is broken if it belongs to one of three subtypes:
  - **Non-word:** multi-token, absent from Hunspell (union of es_* / en_US + en_GB dictionaries) with wordfreq Zipf below τ, and not in the other language's lexicon. Words in the other language's lexicon count as "foreign", not broken. "Truncation" is a sub-label.
  - **Splice:** adapted from Intent-Triggered Anchoring (2610.16516 §4.6). The prefix of one in-lexicon word joins the continuation of another word that appears whole in the same output, with the split at a token boundary.
  - **Duplicate:** a word equal to the previous one, excluding a per-language allowlist.

  τ is tuned on a development split and frozen; τ ∈ {1.5, 2.0} is reported as sensitivity. The rate feeds a decision only if it passes the gate in §5.
- **Grammar (secondary) [decided: Ciro, 2026-11-02].** LanguageTool GRAMMAR + CONFUSED_WORDS matches per 100 words, within-language deltas only. ParallelBench's binary score is secondary. Requires Java ≥ 17.
- **Length and truncation.** Output words and tokens per item, the truncation rate, and the parse/extraction-failure rate.

### 1.3 Cost and speed

Kim et al. 2510.04146 and Peng et al. 2510.18480 set the minimum. The other rows are our additions.

| Metric | Definition | Source | Available today? |
|---|---|---|---|
| NFE per item | forward passes counted in the decode loop | project rule | yes |
| Tokens per forward (TPF) | committed tokens / forwards, on content tokens (before first EOS) and raw | Lafa, Nemotron; ours | yes, derived |
| FLOPs per token / per word | analytic per-forward formula (linear + attention + LM head) from logged `q_tokens`, `n_ctx`, `n_logit_pos`, using each model's `config.json` | Peng Eq. 4; Kim Table 1 | can be computed from traces |
| Arithmetic intensity | FLOPs / bytes moved per forward, against the L4 ridge (~403 FLOP/B dense) | Kim §2, App. A; Peng Eq. 1–2 | computed; bytes need the KV read/write flag |
| Throughput | generated tokens / wall time, system level (B·Lg), plus output words / s | Peng §4.2.4; Kim §3.5 | no (needs timing mode, batch) |
| Latency per item | seconds per item (p50, p95), seconds per output word; prefill/decode split | Kim Fig. 1; survey 2607.12829 §5.3 | no (timing mode) |
| Peak memory and OOM batch | `torch.cuda.max_memory_allocated` and `max_memory_reserved` + one `nvidia-smi` snapshot; largest batch before OOM | Kim §3.5; Peng §5.2.3 | AR only |
| GPU-kernel share (Q2.6) | Σ kernel time from the `torch.profiler` Chrome trace / wall time | 2608.23807 §IV-C | no |
| ~~Energy~~ | out of scope [decided: Ciro, 2026-11-02] | 2610.19855 | — |

**Timing protocol:**
- synchronize only at item edges (CUDA events per forward);
- 5 warmup + 10 measured runs for throughput points;
- static batches with forced output length for the batch sweep (decided, file 01);
- GPU exclusivity recorded.

## 2. Per experiment

| Experiment | Metrics |
|---|---|
| **E0** | Per tokenizer and language, on FLORES devtest references and AR outputs: tokens per alphabetic word (fertility); % of words with ≥ 2 tokens. A large fertility gap within a dLLM–AR pair flags that pair's per-token comparisons. |
| **E2 quality** (Q2.1) | §1.1 per benchmark; §1.2 language fidelity, broken words, grammar (secondary, not optional; consistency fix: Ciro, 2026-11-02), output words per item. dLLM at every speed point of `03-models.md` §2 (decision rules use the primary point); AR greedy. No reference-cell runs in E2. |
| **E2 cost** (Q2.2–Q2.4, Q2.6) | Q2.2: forward passes per item, plus the decomposition tokens per word × forwards per token. Q2.3: latency per item and per word, words/s and tokens/s, FLOPs per token and per word, peak memory, at every point of the curve. Q2.4: throughput vs B up to OOM. Q2.6: GPU-kernel share. Q2.5: estimated waste from batch-1 traces only. |
| **E3a** | §1.1 quality and §1.2 broken words, language fidelity, parse failures, per k / planner budget point. Cost axis: forwards per item and per output word, TPF; FLOPs per word now, seconds per item once timing exists. **Exposure:** % of Spanish multi-token words whose pieces were committed in the same forward, and % crossing a block or sub-block edge. **Planner summary:** forwards needed to reach 90/95/98% of each language's reference score (Sakurai 2610.31576), and Spanish regret (Q3a.5). |
| **E3b** | As E3a, plus realized TPF per arm, the eligibility shortfall (steps with fewer than k eligible positions) and its effect on NFE. Primary: broken words per 100 words. Guard: MGSM + IFEval (block models), MGSM + FLORES (LLaDA, Dream; IFEval not run on them). |

## 3. Statistics

- **Paired bootstrap over items:** 10,000 resamples, 95% CI. Corpus-level metrics (chrF++, IFEval instruction-level) are recomputed on each resample.
- **One primary outcome per question;** Holm correction over model × benchmark.
- **Outcome rules:**
  - "No": the 90% CI lies inside ±δ.
  - "Reverse": the CI excludes 0 in the other direction.
- **Margins δ (smallest effect that matters)** [decided: Ciro, 2026-11-02]:
  - 5 pp accuracy;
  - 2 chrF++;
  - 1 broken word per 100 words;
  - 10% on forward-pass and time ratios.

  For scale: CaRE (2607.24763) reports a binomial SE of about ±4.7 pp at n = 100, and "no significant differences" between 55% and 64% on GSM8K at n = 200.
- **Smallest detectable effect:** reported per benchmark and question, after a 50-item pilot estimates the variance.

## 4. Tooling

- **Scoring** [decided: Ciro, 2026-11-02; test later]: lm-eval `0.4.13` through a "replay" model that returns our generations for lm-eval's exact rendered prompts.
  - Pin `sacrebleu==2.6.0` and spaCy `es_core_news_sm` (needed by IFEval_es and missing from lm-eval's `ifeval` extra).
  - First test it on CPU (`mgsm_native_cot_es --limit 3`). Fallback: re-implement the scorers by copying lm-eval's regex and checkers.
- **New dependencies to approve (AGENTS.md: ask first):**
  - lm-eval, sacrebleu, spaCy + `es_core_news_sm`;
  - `spylls` (Hunspell in pure Python) and the Hunspell dictionaries;
  - fastText + `lid.176`;
  - `language-tool-python` (Java ≥ 17). NVML is not needed: energy is out of scope.

  Approved by Ciro (2026-11-02).

## 5. Human steps attached to metrics

- **Broken-word validation gate, per language:**
  - precision ≥ 0.80 as a point estimate, with the Wilson lower bound reported;
  - stratified recall ≥ 0.80;
  - Cohen's kappa ≥ 0.60 on a double-labelled subset (McHugh 2012).
- **Labels needed per language:** about 100 flagged words, plus 400–800 random unflagged multi-token words, plus 100 words double-labelled by two students.
- **Status:** today 0 of 50 Spanish human labels exist, and there is no English sheet. Owner to be assigned.
