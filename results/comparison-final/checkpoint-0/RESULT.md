English t_dLLM / t_AR = 0.449 (speedup 2.23x), `keep`, batch 1, vs literature range 0.385 to 0.394 (speedup 2.54 to 2.595x; Fast-dLLM v2 Fig. 1, A100, batch 1): out of range, descriptive. SDE (m = 1, τ 1.5): 6.57 vs margin 1.

Checkpoint 0 of the comparison experiment. Measured on the GCP L4 VM, NVIDIA L4 (22.0 GiB visible), bf16, commit 8b3b75a6 (branch `cv/exp-comparison-cp0`, no code changes), 2026-11-09, 19:28 to 23:36 UTC (4.12 h of VM time, 3.85 L4-hours of GPU jobs; see COST.md), one launch. Every number below is measured by this worker unless marked sourced or hypothesis. **No human has reviewed any of it.** Global batch: **16**.

## Tables

### Table 43: decoder validation, global batch, peak memory

Full table: `tables/table43.md`. Memory part: `tables/memory.md` (`smoke_ratio.py memory`).

| Check | Evidence | Result |
|---|---|---|
| (a) batched threshold = official `batch_sample` | CPU `tests/oracle/test_batch_loop_vs_official.py` 44 passed / 0 failed / 0 skipped; GPU `tests/gpu/test_batch_v2_gpu.py` 2 passed / 0 / 0 | pass |
| (b) B = 1, cache off = harness loop | CPU `tests/integration/test_batch_trace_identity.py` 104 passed / 0 / 0 | pass |
| (c) every arm = `co-reveal` at one token per step | CPU `tests/integration/test_arms_check_c.py` 18 passed / 0 / 0 | pass |
| (d) B = 16 vs B = 1, τ 0.9, cache on (48 shared MGSM pilot items) | `tables/check-d-{es,en}.json` | es 4/48 identical (0.083); en 14/48 (0.292) |
| (d) diagnostic, cache off | `tables/check-d-nocache-{es,en}.json` | es 8/48 (0.167); en 16/48 (0.333) |

| Side | Model | Batch | OOM | Reached 1280 cap | Peak allocated GiB | Peak reserved GiB |
|---|---|---|---|---|---|---|
| dLLM (sub-block cache on) | fast-dllm-v2-7b | 16 | no | yes | 16.51 | 21.75 |
| AR | qwen2.5-7b-instruct-ar | 16 | no | yes | 16.23 | 17.04 |

Global batch 16: both fit at batch 16 with the 16 longest IFEval prompts (es and en together), the stop suppressed and 1280 new tokens. No batch-8 memory check was needed.

### GPU and parity tests (step 1)

| Test (job) | Passed | Failed | Skipped |
|---|---|---|---|
| `check_env.py --forward` v2 7B / LLaDA-8B / Qwen2.5-7B (`checkenv-*`) | exit 0, finite logits, peak 14.25 / 14.95 / 14.24 GiB | – | – |
| v2 7B parity vs official generate, `tests/gpu/test_parity_gpu.py` (`gputest-parity-v2`) | 15 | 0 | 0 |
| LLaDA-8B parity, `tests/gpu/test_parity_llada_gpu.py` (`gputest-parity-llada`) | 14 | 0 | 0 |
| batched decoder, `tests/gpu/test_batch_v2_gpu.py` (`gputest-batch-v2`) | 2 | 0 | 0 |
| Qwen `generate_batch` vs `generate_greedy`, `tests/gpu/test_ar_generate_gpu.py` (`gputest-ar-generate`) | 1 | 0 | 1: "llama-3-8b-instruct-ar snapshot not in the local HF cache" (expected: Llama is not downloaded) |

A skip is not a pass. No Qwen loop-parity test exists (as the spec says).

### Table 35: tokens per word and % multi-token words (FLORES+ devtest references, 1012 sentences per language)

From `tables/35.md` (`scripts/fertility.py`; CI95 = percentile bootstrap over sentences, 2,000 resamples, seed 0).

| Tokenizer | Models | Lang | Words | Tokens per word (all tokens, primary) [CI95] | Tokens per word (word-assigned) | % multi-token words [CI95] |
|---|---|---|---|---|---|---|
| qwen2.5 | Fast-dLLM v2 7B, Qwen2.5-7B-Instruct (and Dream) | es | 25,829 | 1.627 [1.615, 1.639] | 1.461 | 33.4 [32.83, 33.95] |
| qwen2.5 | same | en | 21,971 | 1.257 [1.245, 1.269] | 1.080 | 5.91 [5.52, 6.29] |
| llada | LLaDA-8B-Instruct | es | 25,829 | 1.938 [1.926, 1.951] | 1.771 | 49.1 [48.57, 49.53] |
| llada | LLaDA-8B-Instruct | en | 21,971 | 1.251 [1.239, 1.263] | 1.073 | 5.40 [5.03, 5.76] |

es/en ratio of tokens per word: qwen2.5 1.294, llada 1.549. es/en ratio of % multi-token words: qwen2.5 5.65, llada 9.09.

### Table 36: validation of the broken-word metric

absent: no human labels (`results/comparison-final/human_labels/` does not exist). Precision, Wilson interval and Cohen's kappa: absent. Recall: not estimated. The blinded sheets are ready (see Annotation below).

### Table 40: latency smoke (MGSM pilot items, Fast-dLLM v2 τ = 0.9 with sub-block cache vs Qwen2.5-7B-Instruct greedy HF generate)

From `tables/table40.md` (`smoke_ratio.py table`, run once after the diagnostics). Wall = time to finish the same items, with model load and warmup outside the timer (`--warmup 1 --repeats 1`). The primary rows use `--finished-rows keep`. B = 1 uses all 50 items per language; B = 8 and B = 16 use 48 items (6 x 8 and 3 x 16, all batches full).

| lang | batch | n items | dLLM wall s | AR wall s | speedup t_AR / t_dLLM | time ratio t_dLLM / t_AR | dLLM words/s | AR words/s | dLLM tok/s | AR tok/s | dLLM tok/fwd (decode+commit) | dLLM fwd/word (decode+commit) | dLLM fwd/word (decode only) | dLLM prefill fwd (total) | dLLM batch fwd (total) | in range |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| es | 1 | 50 | 495.1 | 749.9 | 1.514 | 0.660 | 11.89 | 6.42 | 25.56 | 16.55 | 1.728 | 1.245 | 1.176 | 50 | 7374 | |
| es | 8 | 48 | 180.6 | 182.3 | 1.010 | 0.990 | 28.36 | 25.29 | 62.66 | 66.63 | 1.701 | 1.299 | 1.230 | 63 | 2037 | |
| es | 16 | 48 | 168.8 | 115.7 | 0.686 | 1.459 | 32.40 | 40.15 | 71.51 | 103.3 | 1.734 | 1.273 | 1.203 | 79 | 1278 | |
| en | 1 | 50 | 349.9 | 778.6 | 2.225 | 0.449 | 18.87 | 7.60 | 34.91 | 16.57 | 2.381 | 0.777 | 0.719 | 50 | 5181 | no |
| en | 8 | 48 | 125.8 | 153.7 | 1.222 | 0.819 | 49.60 | 36.13 | 90.52 | 78.81 | 2.351 | 0.776 | 0.719 | 52 | 1405 | |
| en | 16 | 48 | 114.7 | 114.5 | 0.998 | 1.002 | 53.78 | 49.25 | 101.0 | 106.7 | 2.435 | 0.771 | 0.713 | 68 | 858 | |

Drop sensitivity (`--finished-rows drop`, B = 16 only; a diagnostic, not the primary row):

| lang | batch | drop wall s | speedup t_AR / t_dLLM (drop) | keep-vs-drop identical items |
|---|---|---|---|---|
| es | 16 | 140.1 | 0.826 | 35/48 (0.729), median first diff 164 (`tables/keep-vs-drop-es.json`) |
| en | 16 | 102.2 | 1.120 | 36/48 (0.750), median first diff 229.5 (`tables/keep-vs-drop-en.json`) |

Literature range (`tables/literature-range.json`, written at 19:38:41 UTC, before any timing; sourced, read by the worker from the PDF text layer of arXiv 2509.26328v1, p.1). Fig. 1(b) prints batch-size-1 throughput on an A100: Qwen-2.5-7B-Instruct 39.5 tokens/s and Fast-dLLM v2 (7B) 102.5 tokens/s, a ratio of 2.595. The Fig. 1(a) caption states "2.54× higher throughput than Qwen2.5-7B-Instruct" in A100. Range speedup 2.54 to 2.595 (time ratio 0.385 to 0.394). Decoding rule: not stated in Fig. 1.

Comparison at the batch closest to the literature case (batch 1, English): measured speedup 2.225 (time ratio 0.449), below the range; `in_range` = no (descriptive). Mismatches:
- GPU: A100 there, L4 here.
- Quantity: the paper gives a tokens/s throughput ratio; we give the wall time for the same items. Our tokens/s ratio at en B = 1 is 34.91 / 16.57 = 2.11, also below the range.
- Decoding rule: not stated in Fig. 1. §4.1 says threshold 1 "unless otherwise stated". Fig. 4 reports 101.7 tokens/s at threshold 0.9, which suggests τ = 0.9 [hypothesis].
- Output length and prompt set: not stated for Fig. 1 (GSM8K per Fig. 1(a)). Here, MGSM native-CoT 0-shot English pilot items, mean output tokens dLLM 244.3 vs AR 258.
- Absolute throughputs are lower on the L4: dLLM 34.9 vs 102.5 tokens/s, AR 16.6 vs 39.5 tokens/s (measured vs reported).

Diagnosis [hypothesis, not tested]: the ratio, and both absolute speeds, depend on the hardware and on how each paper's AR baseline was run. Nothing here isolates which mismatch explains the gap.

Descriptive observations [measured, n = 48 to 50 items per cell, one repeat]:
- The dLLM's advantage shrinks with batch size in both languages: en 2.23 / 1.22 / 1.00 and es 1.51 / 1.01 / 0.69 at B = 1 / 8 / 16.
- At B = 16, Spanish is slower than AR (0.69) and English is at parity (1.00).
- Spanish has fewer tokens per forward than English at every batch (1.70 to 1.73 vs 2.35 to 2.44), and more forwards per word (1.25 to 1.30 vs 0.77 to 0.78).

Timing files (`runs/speed/`, gitignored):

| Side | Batch | es | en |
|---|---|---|---|
| dLLM keep | 1 | `20261109-200424-...-dllm-b1-keep.json` | `20261109-201315-...-dllm-b1-keep.json` |
| dLLM keep | 8 | `20261109-210037-...-dllm-b8-keep.json` | `20261109-210442-...-dllm-b8-keep.json` |
| dLLM keep | 16 | `20261109-204704-...-dllm-b16-keep.json` | `20261109-205110-...-dllm-b16-keep.json` |
| AR | 1 | `20261109-201950-qwen2.5-7b-instruct-ar-b1.json` | `20261109-203319-...-ar-b1.json` |
| AR | 8 | `20261109-210755-...-ar-b8.json` | `20261109-211159-...-ar-b8.json` |
| AR | 16 | `20261109-205428-...-ar-b16.json` | `20261109-205734-...-ar-b16.json` |
| dLLM drop | 16 | `20261109-225748-...-dllm-b16-drop.json` | `20261109-230135-...-dllm-b16-drop.json` |
| dLLM keep, cache off | 1 | `20261109-230423-...-dllm-b1-keep-nocache.json` | `20261109-231950-...-dllm-b1-keep-nocache.json` |
| dLLM keep, cache off | 16 | `20261109-231335-...-dllm-b16-keep-nocache.json` | `20261109-232641-...-dllm-b16-keep-nocache.json` |
| memory checks | 16 | dLLM `20261109-195648-fast-dllm-v2-7b-dllm-b16-memory.json`, AR `20261109-200039-qwen2.5-7b-instruct-ar-b16-memory.json` | |

(`...` = `fast-dllm-v2-7b` for dLLM files and `qwen2.5-7b-instruct-ar` for AR files.)

### Power recompute (`tables/sde.csv`, `scripts/table37.py power`)

Contrast: the spec-final Q3a.2 contrast for Fast-dLLM v2, B = 16, at Zipf τ = 1.5. It is the rise in broken words per 100 words from k = 1 to k = 4, Spanish minus English, pooled over MGSM, FLORES+ and IFEval (50 pilot pairs each, n = 150).

| Quantity | Value |
|---|---|
| Pilot estimate (not a decision; no label) | 13.21 |
| Bootstrap SE at pilot n (10,000 resamples, seed 0, strata by benchmark) | 6.80 |
| SE projected to the main n (MGSM 200, FLORES+ 962, IFEval 491; n = 1653) | 2.35 |
| SDE, m = 1 | **6.57** vs margin 1 |
| SDE, m = 5 (Holm, Q3a.2 family) | 8.02 |
| "No reach" = (z0.95 + z0.90) x SE | 6.87 |

Reading [measured arithmetic; the interpretation is for the humans]: at the main n, the projected SE is 2.35. By the script's "No reach" definition, reaching a "No" label (90% interval strictly inside ±1) at m = 1 would need (z0.95 + z0.90) x SE ≤ 1, that is SE ≤ 0.34. So "No" is out of reach (6.87 > 1). The pilot point estimate (13.2) is about twice the SDE. Per the spec, the humans read this, and the run continued.

### Check (d): token agreement, Fast-dLLM v2, global batch 16 vs batch 1 (τ 0.9, keep, MGSM pilot items)

| lang | sub-block cache | identical items | share | median first differing token |
|---|---|---|---|---|
| es | on | 4/48 | 0.083 | 30 |
| es | off (diagnostic) | 8/48 | 0.167 | 29.5 |
| en | on | 14/48 | 0.292 | 39 |
| en | off (diagnostic) | 16/48 | 0.333 | 65 |

The 2 items only the B = 1 side holds (es/en 0241 and 0244) are excluded by `--intersect` and listed in each JSON.

First differing token per differing item (cache on), given as item: token index / block / sub-block. Blocks are 32-token blocks counted from the start of the prompt (p = prompt_len + token index), as `batch_agreement.py` defines them.
- es (44 differ): 0001 77/4/1, 0007 27/4/1, 0013 124/6/3, 0020 33/4/2, 0021 30/3/2, 0024 0/2/1, 0027 27/3/2, 0029 160/8/3, 0032 47/3/3, 0038 6/2/1, 0042 31/5/1, 0050 4/2/2, 0054 186/10/1, 0061 15/3/1, 0066 148/8/0, 0081 176/9/0, 0083 16/2/2, 0099 37/5/1, 0101 30/4/2, 0102 230/10/2, 0105 4/2/0, 0108 18/4/3, 0109 26/4/0, 0112 21/3/3, 0123 4/2/1, 0124 44/5/1, 0129 76/5/2, 0140 6/2/3, 0154 30/4/0, 0158 21/3/2, 0172 13/3/1, 0178 6/2/3, 0179 6/2/2, 0189 86/6/0, 0193 68/8/1, 0196 31/3/2, 0200 30/3/2, 0201 171/8/2, 0208 95/6/1, 0213 88/5/3, 0215 26/3/2, 0222 68/3/3, 0225 4/3/1, 0226 34/4/2.
- en (34 differ): 0007 0/3/0, 0013 147/7/0, 0020 57/4/2, 0024 19/2/2, 0029 90/5/3, 0042 29/4/1, 0050 31/2/3, 0054 41/4/2, 0061 2/2/3, 0066 22/3/1, 0077 104/5/2, 0083 31/2/3, 0101 16/3/3, 0102 72/5/0, 0108 54/5/0, 0109 75/5/0, 0112 30/3/2, 0123 120/5/2, 0129 25/3/2, 0140 168/7/1, 0154 2/3/0, 0158 102/5/2, 0170 238/10/0, 0178 0/2/0, 0179 200/8/1, 0193 42/5/3, 0196 68/4/1, 0200 35/3/2, 0201 37/4/0, 0207 0/2/2, 0208 9/3/0, 0213 27/3/2, 0225 72/4/3, 0226 120/6/2.
- Cache-off per-item first differences: `tables/check-d-nocache-{es,en}.json`.

Diagnosis. Measured: the agreement numbers above and the related measurements below. Every causal statement is a hypothesis.
1. The shared sub-block cache refresh is not the main cause. Turning the cache off on both sides raises agreement only from 4 to 8 of 48 (es) and from 14 to 16 of 48 (en). The 2026-11-09 pre-launch note named "agreement stays low with `--no-block-cache`" as the result that would refute the cache explanation.
2. Some differences start at the first generated token (es 1 item, en 3 items at index 0; many within the first 10 tokens), before any generated block is complete. So batch-shape-dependent bf16 numerics in prefill and decode are a candidate cause (reduction order or kernel choice with a different batch and padded prompt lengths). They would flip near-tied argmax or threshold decisions, and the divergence then propagates. This mechanism was not isolated.
3. Agreement is low even when all rows move in lockstep. Batch-effect check below: top-k k = 1, one token per step, so every row commits its blocks at the same steps; B = 16 and B = 1 agree on 16/100 items at k = 1 and 8/100 at k = 4.
4. The AR model is batch-sensitive too (extra, not a deliverable). Qwen2.5-7B HF generate, B = 16 vs B = 1, on the same smoke items: es 24/48 identical (median first diff 73), en 19/48 (median 81) (`tables/extra-ar-b1-vs-b16-{es,en}.json`). In these n = 48 counts, Fast-dLLM v2 agrees less than Qwen in both languages.
5. Spanish agrees less than English (4 vs 14 of 48 with the cache on) [measured; n = 48; no interval].

### Batch-effect check (MGSM pilot, k = 1 and k = 4, batch 1 vs global batch 16)

Batch 1: `results/cp0-batch1-mgsm/` (runs `runs/cp0-batch1-mgsm-fast-dllm-v2-7b-k{1,4}-b1-s0`). Batch 16: `results/cp0-pilot-mgsm/`. Broken words come from `summary_broken_words_v2.csv` of each experiment: pooled rate per 100 words, CI95 = percentile bootstrap clustered by prompt, 2,000 resamples, seed 0. Descriptive, no label.

| lang | k | BW/100, τ 1.5, B = 1 [CI95] | BW/100, τ 1.5, B = 16 [CI95] | BW/100, τ 2.0, B = 1 | BW/100, τ 2.0, B = 16 | words B = 1 / B = 16 |
|---|---|---|---|---|---|---|
| es | 1 | 1.34 [0.92, 1.78] | 1.40 [0.92, 1.97] | 1.58 | 1.54 | 5,756 / 5,518 |
| es | 4 | 17.58 [14.75, 20.38] | 16.25 [12.78, 20.12] | 18.09 | 17.21 | 5,798 / 5,637 |
| en | 1 | 0.39 [0.14, 0.73] | 0.26 [0.11, 0.45] | 0.39 | 0.28 | 6,653 / 6,424 |
| en | 4 | 3.40 [2.51, 4.39] | 5.51 [2.09, 11.79] | 3.42 | 5.53 | 4,850 / 4,665 |

MGSM score: exact match, flexible-extract (lm-eval 0.4.13 `mgsm_native_cot_*`), counted from `items.csv` `quality_primary`. No interval: see Deviations, item 3.

| k | B = 1, both languages | B = 16, both languages | B = 1 es / en | B = 16 es / en |
|---|---|---|---|---|
| 1 | 69/100 | 75/100 | 32/50 / 37/50 | 36/50 / 39/50 |
| 4 | 27/100 | 31/100 | 9/50 / 18/50 | 11/50 / 20/50 |

Token agreement of each pair of run directories (both languages together, 100 items): k = 1 16/100 identical (0.16), median first diff 32.5 (`tables/batch-effect-k1.json`); k = 4 8/100 (0.08), median first diff 20 (`tables/batch-effect-k4.json`).

Reading [descriptive, MGSM only, n = 50 items per language]:
- Spanish rates move little between batch sizes.
- The English k = 4 rate is higher at B = 16 (5.51, wide interval 2.09 to 11.79) than at B = 1 (3.40).
- As simple arithmetic on these pooled rates (no interval), the MGSM-only es minus en contrast of the k = 1 to k = 4 rise is 13.2 at B = 1 and 9.6 at B = 16.
- Whether the batch biases the table 37 contrast cannot be settled at this n [hypothesis].

### Pilot broken words per benchmark (Fast-dLLM v2, B = 16, τ 1.5; descriptive, pilot items only)

Pooled per 100 words, from `results/cp0-pilot-*/summary_broken_words_v2.csv`, CI95 as above.

| Benchmark | Setting | es | en |
|---|---|---|---|
| MGSM | k = 1 | 1.40 [0.92, 1.97] | 0.26 [0.11, 0.45] |
| MGSM | k = 4 | 16.25 [12.78, 20.12] | 5.51 [2.09, 11.79] |
| MGSM | τ = 0.9 | 1.68 [1.12, 2.34] | 0.23 [0.09, 0.40] |
| FLORES+ | k = 1 | 3.36 [2.28, 4.53] | 0.38 [0.08, 0.72] |
| FLORES+ | k = 4 | 21.89 [18.98, 24.77] | 21.87 [8.69, 35.82] |
| FLORES+ | τ = 0.9 | 4.28 [3.12, 5.49] | 0.31 [0.07, 0.62] |
| IFEval | k = 1 | 6.09 [2.53, 11.54] | 7.16 [0.96, 14.83] |
| IFEval | k = 4 | 51.55 [36.41, 64.81] | 33.00 [23.37, 43.72] |
| IFEval | τ = 0.9 | 5.46 [2.51, 9.98] | 9.02 [1.99, 17.02] |

Notes:
- IFEval en k = 1 has 992 broken words in 13,848 words: 552 non-word and 431 duplicate. Its wide interval suggests a few prompts carry most of them [hypothesis, not examined]. That would also explain part of the large pilot SE.
- At k = 4, duplicates dominate in English MGSM (250 of 257 broken).

MGSM pilot score (exact match, flexible-extract, counts from `items.csv`): k = 1 75/100 (es 36, en 39), k = 4 31/100 (es 11, en 20), τ = 0.9 74/100 (es 35, en 39). FLORES+ chrF++ and IFEval scores are in each `items.csv`. No aggregator with intervals is allowed in this checkpoint (Deviations, item 3), and quality is not part of the checkpoint 0 deliverable.

### R3 masked-word rule agreement under prediction noise (`tables/word_rule_agreement.json`)

Fast-dLLM v2 7B @0661abf, the 9 pilot run directories (3 benchmarks x {k 1, k 4, τ 0.9}, B = 16), 450 samples per language. The check compares the same-word relation that R3 assigns to the step's candidates (from predicted tokens plus the revealed canvas) with the final output's `\p{L}+` words (definitions: `dllm_planners.analysis.word_rule_agreement`).

| Model | Lang | Steps | Candidate pairs | Pair agreement | Wrong join rate | Wrong split rate | Token agreement | Share of steps where a conflict changed | Candidates past output | Ambiguous |
|---|---|---|---|---|---|---|---|---|---|---|
| fast-dllm-v2-7b | es | 75,020 | 869,082 | 0.9515 | 0.0235 | 0.0250 | 0.8671 | 0.2647 | 3,079 | 0 |
| fast-dllm-v2-7b | en | 64,964 | 744,604 | 0.9910 | 0.0043 | 0.0047 | 0.9268 | 0.0532 | 3,021 | 2 |

### Annotation sheets for table 36 (`annotation/`)

- `annotation-es.csv` and `annotation-en.csv`: 150 rows each, drawn at Zipf τ 1.5, seed 0, round-robin over the 9 pilot cells: 100 flagged words (single-token duplicates count as flagged) and 50 unflagged words of 2 or more tokens.
- `annotation-{es,en}-second.csv`: 100 rows each, 50 flagged and the 50 unflagged.
- `annotation-{es,en}-SHORTFALL.txt`: missing 0 (flagged available: es 11,096, en 10,839).
- Keys (`annotation-{es,en}-key.csv`) un-blind the sheets. They are gitignored (checked with `git status --ignored`): do not share them with labellers.

## Plots

none (tier B)

## Deviations and choices

1. **Literature case.** Chosen: 2509.26328 Fig. 1(b) at batch size 1 (A100) together with the Fig. 1(a) caption, range 2.54 to 2.595, `--quantity speedup`. Why: it is the only Fast-dLLM v2 vs Qwen2.5-7B-Instruct case with printed numbers at a batch we time (1). Fig. 5 (τ 0.9, sub-block cache, A100/H100) prints only "1.5x"/"1.8x" at batch 64, and its other values exist only in the plot. Both numbers are throughput ratios. The hi bound is computed from the printed bar labels (102.5 / 39.5).
2. **Diagnostics order.** All three ran, so nothing was dropped. They ran most informative first: batch-effect check, then `drop` runs, then cache-off runs. The cap was never tight (4.12 h of 16), and this order protects the most informative diagnostic against a hard stop.
3. **MGSM score source (spec issue, minor).** The prompt says the batch-effect MGSM score comes "from summary.csv". `results/<exp>/summary.csv` is the `broken_words@1` summary and has no task score. Exact match was counted from `items.csv` (`quality_primary` of `exact_match,flexible-extract`) with `grep -c`, per cell and language. These counts have no bootstrap interval: none of the allowed scripts aggregates task scores in checkpoint 0, and `table37.py table` must not run on the pilot.
4. **Extra outputs, beyond the checklist.** `tables/extra-ar-b1-vs-b16-{es,en}.json` (Qwen B = 1 vs B = 16, CPU only, from the existing smoke files) for the check (d) diagnosis. Also `bench.py aggregate --metric broken_words@2` for the FLORES+ and IFEval pilots, for the per-benchmark table above.
5. **Batch of every cell.**
   - Pilot (`cp0-pilot-mgsm`, `-flores`, `-ifeval`; k = 1, k = 4, τ = 0.9): batch 16.
   - Batch-effect (`cp0-batch1-mgsm`, k = 1, 4): batch 1.
   - Smoke: 1, 8 and 16 for both models.
   - Drop runs: 16.
   - Cache-off runs: 1 and 16.
   - Memory checks: 16.
   - The pilot specs were not edited.
6. **Item counts.** No pilot item was cut, and `--limit` was never passed to `bench.py run`. The smoke used 50 items at B = 1 and 48 items (`--limit 48 --require-full-batches`) at B = 8 and 16, as specified.
7. **Provenance flag.** Every manifest and report records `git_dirty: true` at SHA 8b3b75a. `git_info()` uses `git status --porcelain`, which counts the untracked output folders (`results/comparison-final/`, `results/cp0-*`). `git diff --stat HEAD` is empty, so no tracked file changed. `launch-env.txt` records `dirty: false` because it uses another check.
8. **Literature reading.** I read the PDF text layer myself with the Read tool (page rendering failed because `pdftoppm` is missing). `uv run python scripts/fetch_literature.py --help` ignored `--help` and downloaded all 84 listed PDFs into the gitignored `literature/pdfs/`. No effect on results.
9. **Branch and commits.** Branch `cv/exp-comparison-cp0` was created before any run. No code changed, so nothing is committed (results are never committed).
10. **Dependencies added:** none. **Tests skipped:** only the Llama case of `test_ar_generate_gpu.py` (snapshot not downloaded, expected). `tests/unit/test_cp0_specs.py` was not affected (batch stayed 16).
11. **Table 40 drop row.** Shown in `table40.md` under "Drop sensitivity", with keep-vs-drop agreement, as `smoke_ratio.py table` renders it.

## Absent cells

- Table 36: absent: no human labels (precision, Wilson interval, kappa). Recall: not estimated (the sheet is not designed for it).
- Plots 30 to 34 and tables 37 to 39, 41 and 42: not deliverables of checkpoint 0. Table 37 is not run on the pilot, as specified.

## Failures

None that stopped the run. Minor issues, classified:
- spec: the batch-effect step names `summary.csv` as the MGSM score source, but it has no task score (Deviations, item 3). Worked around with counts from `items.csv`, without intervals.
- model/harness: `scripts/fetch_literature.py` does not handle `--help` and starts the full download (Deviations, item 8). No effect on results.
- model/harness: the manifests' `git_dirty` is true because untracked result folders exist, even though no tracked file changed (Deviations, item 7). This is provenance noise; a reader of `git_dirty` could take these runs for runs on modified code.
- Check (d) agreement is low (es 4/48, en 14/48). That is the expected finding per the spec, reported with its diagnosis above, not a failure.

## Not reviewed by a human

Everything in this folder and in `results/cp0-pilot-{mgsm,flores,ifeval}/` and `results/cp0-batch1-mgsm/`: every table, the literature range and its reading of the paper, the check (d) diagnosis, the power recompute and the cost projections. The diagnosis and every statement marked hypothesis are unverified.
