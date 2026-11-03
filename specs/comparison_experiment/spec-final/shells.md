# Table and plot shells (issue #14)

> - **Status:** empty shells drawn before any run, for every item in `decisions/05-plots-and-tables.md` [decided: Ciro, 2026-11-02]. Revised in phase 2 of the 2026-11-02 review (D1, D2, D3, D4 and the results-schema names). No human has reviewed this file.
> - **Source of every number:** the one results CSV (`results-schema.md`). Column names in backticks are `results-schema.md` names; "derived" quantities are computed by the script from that CSV, with the definitions in `results-schema.md` ("Derived, not stored"). Planning verdicts ("can decide", "depends", "cannot decide at this n") are computed by the script from the CSV with the rule of `preregistration.md` §4; they are not a separate source [decided: one CSV, D2].
> - **Common conventions** [proposed: spec-writer, OD-59]: es is drawn in one fixed color and en in another throughout; dLLMs as filled markers and AR as hollow markers. Displayed intervals are percentile intervals, **unadjusted**: CI95 for display and CI90 for the containment test of "No". Holm-adjusted p-values decide "Yes" and "Reverse" (`preregistration.md` §2.2). Every figure footer names the GPU (L4), dtype (bf16), batch size, decoding (greedy, or "Dream sampled T 0.1, top-p 0.9, top-k 50; 2 seeds"), the commit SHA and the CSV it was built from.
> - **Decision labels** are those of `preregistration.md` §2.2, with the question-specific sets quoted in each shell: "Yes", "No", "No (effect below δ)", "Reverse", "Inconclusive" for contrasts; "AR faster", "equivalent", "dLLM faster", "unresolved" (Q2.4); "passes", "borderline", "overhead-bound" (Q2.6); "unique best", "tied within δ", "top ahead", "inconclusive", "not reached" (Q3a.4); "carries over", "does not carry over", "inconclusive" (Q3a.5); the Q3b.1 and Q3b.2 sets. The planning verdict is a separate column or footer entry and never changes a label [D2].
> - **Additions:** no new item. Every question in `decisions/01` has a shell, except Q3b.4 (backlog, no runs) and Q2.7 (a scope decision; its descriptive AR-path check is a row group of T2.2). Where a decided table lacked a column for its question's decision label, I added one, marked [proposed addition] (OD-59). Every plot shell has a legend line (the eight that lacked one are F2.3, F2.4, F2.5, F2.6, F2.7, F3a.1, F3a.3 and F3b.1).
> - Each shell states: the question it answers, the reading that means **yes**, the reading that means **no**, and **what changes in the plan**.

---

## E0

### T0.1. Tokens per word and share of multi-token words, by tokenizer and language (FLORES+ devtest references and AR outputs)

| `tokenizer_id` (models using it) | `text_source` | `lang` | Words (n) (sum of `out_words`) | `tokens_per_word` [CI95] (`retok_tokens` ÷ `out_words`) | % words with ≥ 2 tokens [CI95] (`multi_token_words` ÷ `out_words`) | es / en ratio of `tokens_per_word` | Within-pair fertility difference flag |
|---|---|---|---|---|---|---|---|
| `qwen2.5` (Fast-dLLM v2 7B, Dream-v0-Instruct-7B, Qwen2.5-7B-Instruct) | `flores-devtest-ref` | es | | | | | |
| `qwen2.5` | `flores-devtest-ref` | en | | | | | |
| `qwen2.5` | `own-output` (Qwen2.5-7B outputs: MGSM / MMLU-ProX / IFEval / FLORES) | es | | | | | |
| `qwen2.5` | `own-output` (same) | en | | | | | |
| `llada` (LLaDA-8B-Instruct) | `flores-devtest-ref` | es | | | | | |
| `llada` | `flores-devtest-ref` | en | | | | | |
| `llama-3` (Llama-3-8B-Instruct) | `flores-devtest-ref` | es | | | | | |
| `llama-3` | `flores-devtest-ref` | en | | | | | |
| `llama-3` | `own-output` (Llama-3 outputs, per benchmark) | es | | | | | |
| `llama-3` | `own-output` (same) | en | | | | | |
| `llada` | `reretokenized-output` (Llama-3 outputs re-tokenized under `llada`; `source_row_id`) | es | | | | | |
| `llada` | `reretokenized-output` (same) | en | | | | | |
| `nemotron` (Nemotron-Labs-Diffusion-8B, if gated in) | `flores-devtest-ref`; Nemotron AR-mode outputs (`own-output`) | es / en | | | | | |

Footer: word = a `\p{L}+` run (OD-24); one definition of tokens per word, the canonical re-tokenized count (`retok_tokens`), for every row [decided: Ciro, 2026-11-02, OD-89; the gap to the generated-token count is reported as a diagnostic]; E0 rows are keyed by `tokenizer_id`.

- **Answers:** Q0.1 (descriptive).
- **Yes / no reading:** not a yes/no question. Pair flag: "flagged" when the tokens per word of the two models of a pair differ by more than 10% in either language [threshold proposed, OD-32]; "ok" otherwise. "Flagged" marks the pair's per-token comparisons; "ok" marks nothing.
- **Plan change:** a flagged pair has its per-token comparisons (TPF, FLOPs per token, tokens/s) marked and its per-word comparisons primary. Expected to flag LLaDA vs Llama-3 [hypothesis].
- Style source: Fayyaz 2610.25835 Table D.1.

---

## E2: dLLM vs AR, quality, speed and cost, es vs en

### T2.1. dLLM vs AR quality at the dLLM's primary point, by pair, benchmark and language

| Pair | Benchmark | Lang | `score_primary` dLLM [CI95] | AR score [CI95] | Δ = dLLM − AR [CI95] | es − en contrast of Δ [CI95] | Decision label (§2.2) | Planning verdict at n (§4) | Truncation % (`truncated`; dLLM / AR) | Words per item (`out_words`; dLLM / AR) | Language fidelity, response pass % (`lang_fid_response_pass`; dLLM / AR) | Broken words per 100 words (`bw_broken` ÷ `bw_scored_words`; dLLM / AR) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fast-dLLM v2 τ 0.9 / Qwen2.5-7B | MMLU-ProX | es | | | | (one value per pair × benchmark, on the es row) | | | | | | |
| | MMLU-ProX | en | | | | | | | | | | |
| | FLORES (chrF++) | es (en→es) | | | | | | | | | | |
| | FLORES (chrF++) | en (es→en) | | | | | | | | | | |
| | MGSM (descriptive) | es / en | | | | | — | | | | | |
| | IFEval (descriptive) | es / en | | | | | — | | | | | |
| LLaDA-8B k = 2 / Llama-3-8B | MMLU-ProX | es / en | | | | | | | | | | |
| | FLORES | es / en | | | | | | | | | | |
| | MGSM (descriptive) | es / en | | | | | — | | | | | |
| Dream-7B k = 2 (2 seeds) / Qwen2.5-7B | MMLU-ProX | es / en | | | | | | | | | | |
| | FLORES | es / en | | | | | | | | | | |
| | MGSM (descriptive) | es / en | | | | | — | | | | | |
| Nemotron diffusion τ 0.9 / Nemotron AR mode (Q2.8, if gated in) | MMLU-ProX, FLORES, MGSM, IFEval | es / en | | | | | | | | | | |

Footer:
- Holm family per question (Q2.1 m = 6; Q2.8 m = 2); δ (5 pp MMLU-ProX, MGSM, IFEval; 2 chrF++ FLORES); the Holm-TOST sensitivity is printed beside every "No" as "No (Holm-TOST sensitivity)" with its Holm-adjusted p-value; a disagreement with the primary label is stated in the text.
- Planning verdict from the `preregistration.md` §4 table: "SDE, Holm", "'No' reach, unadjusted CI90 (primary)" and "Planning verdict at n" for the row's question × benchmark.
- The Q2.1 floor-gate result per model × benchmark (OD-33).
- Flags (decided, OD-73, Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 15)): DT5 (truncation imbalance, `truncated`, flagged at 5 pp); DT6 (MMLU-ProX extraction asymmetry, `mmlu_symmetric_correct` beside `mmlu_lmeval_correct`, flagged at 5 pp). Flags change no label.
- Companion column group "within-language only": `grammar_binary_ok` share (ParallelBench grammar, secondary; OD-87) and `grammar_matches` per 100 `out_words`.

- **Answers:** Q2.1; Q2.8 (Nemotron rows).
- **Yes:** the es − en contrast of Δ has a Holm-adjusted p < 0.05 with the estimate below 0 on MMLU-ProX or FLORES: the dLLM loses more against its AR in Spanish.
- **No:** the 90% CI (unadjusted) of the contrast lies inside ±5 pp (MMLU-ProX) or ±2 chrF++ (FLORES). The labels follow the precedence table of `preregistration.md` §2.2, with "No (effect below δ)" when a detectable effect lies inside ±δ.
- **Plan change:** "Yes" keeps E3's Spanish motivation and points Q3a.1 at it; "No" leaves E3's Spanish motivation to Q3a.1/Q3a.2; a model below the floor gate on a benchmark does not enter E3 for it. For Q2.8, "Yes" means the paradigm alone costs more in Spanish.
- Style source: reviewer E0/E2.

### F2.1. Quality vs speed at batch 1 on the L4

- **Title:** "Quality vs seconds per item at batch 1 (L4, bf16): dLLMs at their speed points and their AR partners, Spanish vs English"
- **x:** `wall_s` per item, p50, log scale (s). Horizontal error bar: p25–p75 [proposed].
- **y:** `score_primary` in its own unit (accuracy % for MGSM, MMLU-ProX, IFEval; chrF++ for FLORES), with CI95 (unadjusted).
- **Encodings:** color = model (Fast-dLLM v2, LLaDA, Dream, Nemotron, Qwen2.5-7B AR, Llama-3-8B AR, Nemotron AR mode); LLaDA and Dream: a line through their two speed points (k = 2, k = 4), the primary point (k = 2) marked with a larger marker. **Fast-dLLM v2 and Nemotron: one point each, at τ = 0.9 only** (the only threshold point in E2, `decisions/03` §2). For Fast-dLLM v2 that point is the primary timing point `V2-t0.9`, sub-block cache off (OD-76); its quality cell is `V2-t0.9`. The cache-on point `V2-t0.9-sbc` has no quality run, so it is not plotted here; it appears in F2.2 and T2.2 only. Each AR is a single hollow point; a thin connector joins each dLLM to its AR partner.
- **Panels:** rows = benchmark (MMLU-ProX, FLORES, MGSM, IFEval), columns = language (es, en).
- **Legend:** model and point type; notes "no k = 1 point in E2" and "Fast-dLLM v2 and Nemotron: single τ = 0.9 point".
- **Answers:** Q2.1 (y-axis gaps) and Q2.3 (x-axis gaps).
- **Yes reading:** in the es panels the dLLM-AR vertical gap (Q2.1) or the dLLM's x-advantage (Q2.3) is worse than in the en panels, beyond δ. **No reading:** the gaps in es and en panels are the same within δ. The decision itself comes from T2.1 and T2.2 labels.
- **Plan change:** as T2.1 and T2.2.
- Style sources: LLaDA 2502.09992 Fig. 5; Lafa 2610.28559 Fig. 8; TiDAR 2511.08923 Fig. 4.

### F2.2. Throughput vs batch size on the L4 (all three dLLM–AR pairs)

- **Title:** "Output words per second vs batch size (L4, bf16, static batches, forced output length): dLLM vs AR, Spanish vs English"
- **x:** batch size B (`batch_size`), log₂ scale, from 1 to each model's OOM batch (`status` = `oom` marks it).
- **y (main panel row):** words/s (derived), the Q2.4 quantity defined in `preregistration.md` Q2.4 (decided numerator, OD-37, Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 14); the pre-EOS words/s is printed beside it as a sensitivity), mean over the 10 measured batches with CI95.
- **y (secondary panel row):** tokens/s (derived).
- **Encodings:** color = model; line style = language (solid es, dashed en); Fast-dLLM v2 drawn twice: sub-block cache on and off (`sub_block_cache`, marker shape); the OOM batch of each model marked with an "×" at the axis edge; the crossover band shaded between the last B labelled "dLLM faster" and the first B labelled "AR faster" (labels per `preregistration.md` Q2.4). Dream (k = 2, primary point `DR-k2`) is drawn as a full-canvas sweep (D1).
- **Panels:** columns = pair: Fast-dLLM v2 vs Qwen2.5-7B; LLaDA vs Llama-3-8B; **Dream vs Qwen2.5-7B (Dream route, D1)**; rows = words/s, tokens/s; a second figure for the FLORES prompt bucket if run.
- **Legend:** model, cache on/off, language, crossover band, OOM marker.
- **Footer:** DT3 (share of forced tokens past each item's first EOS, per cell, derived; OD-37); the Q2.4 labels per cell; `batch_nfe` for the full-canvas batches.
- **Answers:** Q2.4, for the three pairs.
- **Yes reading** (the AR overtakes): "AR faster" at some B below the OOM batch; its position per language is the answer. **No reading:** "dLLM faster" (or "equivalent") up to the model's OOM batch in both languages. "Unresolved" is printed as itself and is not read as either.
- **Plan change:** a crossover at B ≤ 2 → the dLLM advantage is single-user only on the L4; no crossover before a model's OOM batch → the OOM batch is reported and an 80 GB GPU is needed to see the crossover (human request). This applies to LLaDA, Dream and Fast-dLLM v2. Dream's sweep, like LLaDA's, has no separate prefill and its time is set by the canvas (DT1).
- Style sources: Kim 2510.04146 Fig. 4; Peng 2510.18480 Fig. 2; Fast-dLLM v2 Fig. 5.

### F2.3. Latency vs output length at batch 1

- **Title:** "Latency vs forced output length at batch 1 (L4): prefill and decode for AR and block models, total for full-canvas models"
- **x:** forced output length (tokens), with a secondary top axis in output words using each model's tokens per word in that language (`tokens_per_word`).
- **y:** seconds per item (`wall_s`); a second panel row in seconds per output word and a third in seconds per output token (`wall_s` ÷ `out_tokens_content`), as `decisions/05` asks for both.
- **Encodings:** stacked bars or stacked areas: prefill (light, `prefill_s`) and decode (dark, `decode_s`) for AR and block models; a single total bar (`wall_s`) for LLaDA and Dream labelled "no separate prefill (not applicable)"; color = model; hatch = language. AR prefill and decode come from the loop rows (`engine` = `our-loop`); the HF rows give totals only.
- **Legend:** prefill (light) and decode (dark); total bar for full-canvas models; color = model; hatch = language.
- **Panels:** columns = pair; rows = per item, per word, per token.
- **Answers:** Q2.3 (where the time goes).
- **Yes reading:** descriptive support for Q2.3: the Spanish speed gap comes from prefill (longer Spanish prompts). **No reading:** the gap comes from decode or from output length, not from prefill. Descriptive only; it decides nothing.
- **Plan change:** none by itself; it explains T2.2.
- **Forced lengths** [proposed: spec-writer, OD-23]: 128, 256, 512 tokens on MGSM-0 prompts. The timing is in the cost table (decided, OD-84, Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 11)): about 19.5 h at 100 items per language (the five components sum to 19.5); cut option X20 (50 items per language, about 10 h).
- Style source: Kim Fig. 1 and Fig. 3.

### F2.4. Short vs long prompt interaction

- **Title:** "dLLM / AR wall-clock ratio per MGSM problem, 0-shot vs 8-shot native CoT, Spanish vs English (L4, batch 1)"
- **x:** prompt condition: 0-shot, 8-shot (categorical).
- **y (top row):** geometric mean of `wall_s` (dLLM) ÷ `wall_s` (AR) per problem (log scale, ratio), CI95.
- **y (bottom row):** MGSM accuracy (%) per model, CI95.
- **Encodings:** one line per language (es solid, en dashed) connecting 0-shot to 8-shot; the Q2.9 interaction value with CI95 printed in each panel.
- **Legend:** language (es, en); the interaction value with its CI, per panel.
- **Panels:** columns = pair (LLaDA / Llama-3 [primary]; Dream / Qwen2.5-7B; Fast-dLLM v2 / Qwen2.5-7B).
- **Answers:** Q2.9 (one primary contrast, m = 1; OD-62).
- **Yes:** in the LLaDA panel the es line rises more steeply than the en line: the interaction has a p < 0.05 (single contrast, no Holm) and its CI95 lies above 0. **No:** the interaction's CI90 lies inside ±10%.
- **Plan change:** "Yes" → long Spanish prompts favor the AR more; E3a-2's seconds axis states the prompt length; "No" → prompt length and language do not interact for this pair.
- Style source: new (Peng §5.1 and Kim Fig. 1 vary prompt length in English only, per `decisions/05`).

### F2.5. Language cost decomposition (forest plot)

- **Title:** "Spanish / English ratios of cost components per dLLM, MGSM (same problems), with 95% CIs"
- **y (rows):** per dLLM (Fast-dLLM v2 τ 0.9, Nemotron τ 0.9, LLaDA k = 2, LLaDA k = 4, Dream k = 2, Dream k = 4), the components: `out_words` per item; `tokens_per_word`; forwards per content token (`nfe_total` ÷ `out_tokens_content`); forwards per item (`nfe_total`); forwards per word (cell; `nfe_total` summed ÷ `out_words` summed).
- **Secondary row group (DT2, no label):** es − en contrast of log(1 / content TPF) (`tpf_content`), shown beside the primary with its CI95; it explains whether the forwards difference comes from words, tokens or forwards per token [proposed, OD-71].
- **x:** es / en ratio, log scale, with a vertical line at 1 and a shaded band from 1/1.1 to 1.1 (δ = 10%).
- **Encodings:** point + CI95; threshold models (decision rows of Q2.2) in solid markers; LLaDA and Dream (descriptive; forwards per item fixed by construction) in hollow markers.
- **Legend:** solid = threshold models (decision rows); hollow = full-canvas models (descriptive); band = δ.
- **Answers:** Q2.2 (primary: forwards per problem, `decisions/01` Q2.2).
- **Yes:** for Fast-dLLM v2 (and Nemotron), the forwards-per-item es/en ratio is above 1 with a Holm-adjusted p < 0.05. **No:** its CI90 lies inside the 1/1.1–1.1 band.
- **Plan change:** "Yes" confirms the double multilingual tax with English measured; the E3a-2 cost axis stays per word as decided. The DT2 row is read beside the primary, never in place of it.
- Style source: Fayyaz Fig. D.1.

### F2.6. Roofline on the L4

- **Title:** "Roofline on the NVIDIA L4: achieved FLOP/s vs arithmetic intensity per model and phase (batch 1 and largest batch)"
- **x:** arithmetic intensity (`arith_intensity`, FLOP/byte), log scale.
- **y:** achieved FLOP/s per phase (derived): (`flops_prefill` + `flops_step` + `flops_commit`) ÷ the phase time (`prefill_s`, `decode_s`, `commit_s`, CUDA events; our loop only for `commit_s`), log scale. Per-phase bytes (`bytes_prefill`, `bytes_step`, `bytes_commit`) feed the x-value of each phase.
- **Encodings:** the memory roof (slope = 300 GB/s) and the compute roof (121 TFLOP/s dense bf16), ridge near 403 FLOP/B [hypothesis: spec-sheet values as reported by agent, unverified]; points per model × phase: AR prefill, AR decode, Fast-dLLM v2 block forward, LLaDA canvas forward, Dream canvas forward at B = 1 and at its largest batch (D1); marker size = batch size; color = model.
- **Panels:** none (one panel); a second panel for the largest batch if crowded.
- **Legend:** model, phase, marker size = batch size; roofs. Loop walls are trace-mode only (per-forward synchronization).
- **Answers:** the "full story" of E2 (kept by Ciro); no decision rule.
- **Yes reading:** a phase is memory-bound on the L4 when its point lies left of the ridge (about 403 FLOP/B). **No reading:** it is compute-bound when its point lies right of the ridge. Descriptive only; it decides nothing.
- **Plan change:** none; it explains F2.2.
- Style sources: Kim Fig. 2; Peng §5.2.

### T2.2. Cost at batch 1 and at the largest batch

| Model (cell) | `engine` | Lang | `batch_size` (B) | `wall_s` p50 (s per item) | `wall_s` p95 | words/s (derived) | tokens/s (derived) | `flops_per_word` | `peak_mem_allocated_gib` | `peak_mem_reserved_gib` | `gpu_kernel_share` [CI95] | Q2.6 label | OOM batch (`status` = `oom`) | Q2.3 (i) per-language label (own family, m = 12; OD-68, decided) | Q2.3 (ii) es−en label (primary; OD-35, decided) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fast-dLLM v2 τ 0.9 (`V2-t0.9`) | `our-loop` | es | 1 | | | | | | | | | | | | |
| Fast-dLLM v2 τ 0.9 (`V2-t0.9`) | `our-loop` | en | 1 | | | | | | | | | | | | — |
| Fast-dLLM v2 τ 0.9, cache off / on (`V2-t0.9`, `V2-t0.9-sbc`) | `our-loop` | es / en | max | | | | | | | | | | | — | — |
| LLaDA k = 2 (`LL-k2`) | `our-loop` | es / en | 1 | | | | | | | | | | | | |
| LLaDA k = 4 (`LL-k4`) | `our-loop` | es / en | 1 | | | | | | | | | | | | — |
| LLaDA k = 2 (`LL-k2`) | `our-loop` | es / en | max | | | | | | | | | | | — | — |
| Dream k = 2 (`DR-k2`) | `our-loop` | es / en | 1 | | | | | | | | | | | | |
| Dream k = 2 (`DR-k2`), batch sweep (D1) | `our-loop` | es / en | max | | | | | | | | | | | — | — |
| Dream k = 4 (`DR-k4`) | `our-loop` | es / en | 1 | | | | | | | | | | | | — |
| Nemotron τ 0.9 / AR mode (if gated in) | `our-loop` / `hf-generate` | es / en | 1, max | | | | | | | | | | | | |
| Qwen2.5-7B AR, `prompt_route` = Fast-dLLM v2 | `hf-generate` | es / en | 1, max | | | | | | | | | | | — | — |
| Qwen2.5-7B AR, `prompt_route` = Dream (D1) | `hf-generate` | es / en | 1, max | | | | | | | | | | | — | — |
| Qwen2.5-7B AR (Q2.7 check) | `our-loop` | es / en | 1 | | | | | | | | | | | — | — |
| Llama-3-8B AR | `hf-generate` | es / en | 1, max | | | | | | | | | | | — | — |
| Llama-3-8B AR (Q2.7 check) | `our-loop` | es / en | 1 | | | | | | | | | | | — | — |

Footer: benchmark (MGSM-0 and FLORES, separate blocks); GPU exclusivity (`gpu_exclusive`); warmup and measured counts (`is_warmup`, `repeat_idx`: 5 warmup and 10 measured runs); timing order (`timing_order`: randomized or interleaved, DT4) and clocks and temperature (`gpu_sm_clock_mhz`, `gpu_temp_c`); the Q2.7 ratio t_loop / t_HF per AR model. The OOM batch of Dream is unknown until it runs (OD-85). The `gpu_kernel_share` numerator is the sum of kernel durations (decided, OD-88, Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 12)), with `gpu_kernel_overlap_s` recorded beside it; the union is used only if a profile shows the overlap is material (open follow-up). Dream is timed with seed 0 (decided, OD-34).

DT1 (full-canvas cells, LLaDA and Dream): the Q2.3 time is set by the cap and k; the expectation is preregistered and an adjusted value is printed beside G (`preregistration.md` §2.3).

- **Answers:** Q2.3 (column (i) at B = 1: per-language; column (ii): es−en interaction), Q2.4 (B = max, OOM batch), Q2.6 (kernel share); Q2.7 (descriptive rows).
- **Q2.3 (ii), yes:** the es − en difference of log(t_dLLM / t_AR) has a Holm-adjusted p < 0.05 with the estimate above 0: the dLLM's batch-1 speedup is smaller in Spanish. **No:** its CI90 lies inside ±10% (unadjusted).
- **Q2.3 (i), yes:** per language, mean log(t_dLLM / t_AR) below 0 with a Holm-adjusted p < 0.05 (the dLLM is faster in that language). Own family, m = 12 (16 with Nemotron). The rule is decided (OD-68, Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 5)), so the column shows the label.
- **Q2.6:** "passes" if the CI95 lower bound of `gpu_kernel_share` ≥ 70%; "overhead-bound" if the CI95 upper bound < 70%; otherwise "borderline" (`preregistration.md` Q2.6; the two-sided CI95 is by design, OD-40).
- **Plan change:** an "overhead-bound" dLLM path → no speed claims for it until the loop is optimized; a Q2.3 (ii) "Yes" → E3a-2 reports seconds per item next to forwards per word. A Dream sweep that stops before its OOM batch is reported as such, not as "no crossover".
- Style source: reviewer E0/E2.

### F2.7. Estimated straggler waste in static batches

- **Title:** "Estimated share of forward passes wasted waiting for the slowest request in a static batch, from batch-1 traces (no extra GPU time)"
- **x:** batch size B (2 to 64), log₂ scale.
- **y:** wasted forward fraction (0–1): for Fast-dLLM v2 τ 0.9, Σ over sub-blocks (max − mean of the per-row decode forwards in `subwindow_nfe`) ÷ Σ max; for the AR, (max − mean `out_tokens_content`) ÷ max.
- **Encodings:** color = model (Fast-dLLM v2, Qwen2.5-7B AR, Llama-3-8B AR); line style = language; band = 95% Monte Carlo interval over 10,000 random batches (OD-38); LLaDA and Dream are noted in the legend as "0 by construction (fixed steps)".
- **Legend:** model; language; band; "0 by construction" note for full-canvas models.
- **Panels:** columns = benchmark (MGSM, FLORES).
- **Answers:** Q2.5 (descriptive); issue #12's straggler hypothesis.
- **Yes / no reading:** descriptive. **Yes reading:** a higher Spanish curve would mean that batching costs a threshold dLLM more in Spanish [hypothesis until estimated]. **No reading:** the Spanish and English curves lie within the Monte Carlo band of each other.
- **Plan change:** none; it explains Q2.4. A large estimated waste could motivate the HF continuous-batching AR curve as an engine ceiling [proposed, optional; OD-80].
- Style source: BlockServe 2607.08930 Fig. 4.

---

## E3a: parallelism and published planners

### F3a.1. Score relative to k = 1 vs tokens per step

- **Title:** "Score relative to each language's own k = 1 point vs tokens per step (top-k × co-reveal), Spanish vs English"
- **x:** tokens per step k ∈ {1, 2, 4, 8} (`k_tokens_per_step`), log₂ scale.
- **y:** score(k) − score(k = 1) in the benchmark's unit (accuracy pp; chrF++), with CI95 bands; a secondary y-tick scale in % of the k = 1 score [proposed].
- **Encodings:** es and en lines (color); band = CI95; the k = 4 DiD with its decision label printed in each panel; a dotted horizontal band at ±δ.
- **Legend:** language (es, en); CI95 band; δ band; decision label per panel.
- **Panels:** rows = model (Fast-dLLM v2, LLaDA; Dream, Nemotron in tier 2); columns = benchmark (MGSM, FLORES, IFEval for block models).
- **Answers:** Q3a.1.
- **Yes:** at k = 4 the es line lies lower than the en line, with the DiD's Holm-adjusted p < 0.05 and the estimate below 0. **No:** the DiD's CI90 lies inside ±δ (unadjusted). Otherwise "Reverse" or "Inconclusive" as in `preregistration.md` §2.2.
- **Plan change:** "Yes" → Spanish quality is more sensitive to parallelism; E3b motivated on quality grounds. Q3a.1 and Q3a.2 both "No" → E3b loses its Spanish motivation (human decides whether it still runs; OD-6).
- Style source: ParallelBench 2510.04767 Figs. 3, 7.

### F3a.2. Broken words per 100 words vs k

- **Title:** "Broken words per 100 words vs tokens per step, Spanish vs English, by type (non-word, splice, duplicate)"
- **x:** k ∈ {1, 2, 4, 8} (categorical), es and en bars side by side.
- **y:** broken words per 100 scored words (`bw_broken` ÷ `bw_scored_words`, pooled ratio; OD-25).
- **Encodings:** stacked bars by subtype (`bw_nonword`, `bw_splice`, `bw_duplicate`); total with CI95 whisker; hatch = language.
- **Panels:** rows = model; columns = benchmark.
- **Legend:** subtype, language; footer: validation-gate status per language (precision, recall, kappa); τ_Z.
- **Answers:** Q3a.2.
- **Yes:** from k = 1 to k = 4 the es total rises more than the en total, with a Holm-adjusted p < 0.05 and the estimate above 0. **No:** the DiD's CI90 lies inside ±1 broken word per 100 words.
- **Plan change:** "Yes" → H-001's contrast holds on standard benchmarks; E3b motivated. "No" → E3b's Spanish-specific motivation weakens. If the validation gate fails in a language, the figure is labelled exploratory.
- Style source: new.

### T3a.1. E3a-1 decision table at k = 4

| Model | Benchmark | Outcome | DiD at k = 4 (es − en) | CI95 (unadjusted) | Holm-adjusted p | SDE, Holm (§4) | Planning verdict at n (§4) | δ | Decision label (§2.2) |
|---|---|---|---|---|---|---|---|---|---|
| Fast-dLLM v2 | MGSM | score (pp) | | | | | | 5 pp | |
| Fast-dLLM v2 | FLORES | chrF++ | | | | | | 2 | |
| Fast-dLLM v2 | IFEval | `ifeval_prompt_strict` (pp) | | | | | | 5 pp | |
| LLaDA | MGSM | score (pp) | | | | | | 5 pp | |
| LLaDA | FLORES | chrF++ | | | | | | 2 | |
| Fast-dLLM v2 | MGSM / FLORES / IFEval | broken words per 100 words | | | | | | 1 | |
| LLaDA | MGSM / FLORES | broken words per 100 words | | | | | | 1 | |
| Dream, Nemotron (tier 2, own family) | as above | as above | | | | | | | |
| Per-word matching check (Q3a.1) | per row | label changes? (yes / no) | | | | | | | |

- **Answers:** Q3a.1 (score rows), Q3a.2 (broken-word rows).
- **Yes / no:** as F3a.1 and F3a.2; the label column is the decision, with the labels of `preregistration.md` §2.2. The planning column is printed beside it and never changes it.
- **Plan change:** as F3a.1 and F3a.2.
- Style source: reviewer E3.

### T3a.2. Validity per language and cell

| Model | Cell (`planner_count_rule`, `k_tokens_per_step` or `tau`) | Lang | `tpf_content` (TPF content) | `tpf_raw` (TPF raw) | Truncation % (`truncated`) | Extraction failures % (`mgsm_extraction_failed`, `mmlu_extraction_failed`) | Exposure: `exp_cocommitted_words` ÷ `exp_multipiece_words` [CI95] | % of multi-token words crossing a block or sub-block edge (`exp_cross_edge_words` ÷ `exp_multipiece_words`) | Share of forced tokens past first EOS (DT3, derived) | Q3a.3 gate (k = 4 row only) |
|---|---|---|---|---|---|---|---|---|---|---|
| Fast-dLLM v2 | k = 1 | es | | | | | (0 by construction) | | | — |
| Fast-dLLM v2 | k = 2 / 4 / 8 | es | | | | | | | | (k = 4 row) |
| Fast-dLLM v2 | τ = 0.9 | es | | | | | | | | — |
| Fast-dLLM v2 | each | en | | | | | | | | — |
| LLaDA | k = 1 / 2 / 4 / 8 | es / en | | | | | | | | (k = 4, es) |
| Dream, Nemotron (tier 2) | each | es / en | | | | | | | | |

Footer: the Q3a.3 gate (decided, OD-44, Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 3)) uses the k = 4 Spanish exposure of the main-run cells V2-k4 and LL-k4 on non-pilot items. E3b runs for a model unless the upper bound of the 95% CI of that exposure is below 10%; the point estimate is printed beside the CI. The zone default resolves CONFLICT-1.

- **Answers:** Q3a.3 (the gate) and the validity of every E3a cell.
- **Yes (gate passes):** the upper bound of the 95% CI of Spanish exposure at k = 4 is at or above 10%, so E3b runs for that model. **No (gate fails):** the upper bound is below 10%, so E3b does not run for that model. The point estimate is printed beside the CI.
- **Plan change:** gate fails → no E3b for that model. Validity: a cell whose `tpf_content` does not increase with k, or whose truncation exceeds 1% in Spanish, is flagged before its decision rows are read. A cell with a large share of tokens past EOS is read with that caveat (DT3).
- Style source: reviewer E3.

### F3a.3. Planner frontier

- **Title:** "Score vs forward passes per output word for published planners, by model and language (with seconds per item once timing exists)"
- **x:** forwards per word (cell; `nfe_total` ÷ `out_words`), log scale. A second version of the figure uses `wall_s` per item (s, log) once timing exists.
- **y:** score in the benchmark's unit, CI95.
- **Encodings:** one curve per planner (model default, top-k, `threshold`, `factor`, EB-Sampler, PARD, DUS) through its 2–3 budget points; marker shape = `planner_count_rule` × `planner_grouping_rule`; planners without a mapped family are labelled `published-only` (decided, OD-81: `results-schema.md` names); the ordering score (`planner_ordering_score`) is a third axis, shown as a separate marker, not as a planner (decided, OD-82, Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 20)). The Spanish-best planner at each cost level highlighted; vertical dotted lines at the two decision cost levels (Spanish top-k k = 2 and k = 4 forwards per word).
- **Panels:** rows = model (Fast-dLLM v2, LLaDA; Dream tier 2); columns = language (es, en); a separate figure per benchmark.
- **Legend:** planner (marker shape), ordering score, language, cost-level lines, "unique best" highlight.
- **Answers:** Q3a.4. The top planner at each level is the argmax of the full-sample Spanish score, fixed once (D4). Per other planner, the test is one-sided at α = 0.025 / (K − 1), where K − 1 is the number of comparisons made with the top planner, applied at the (100 × α)th percentile of the bootstrap distribution of d_j. [decided: Ciro, 2026-11-02, on the orchestrator's recommendation: item 7 read as Bonferroni over the K − 1 comparisons actually made] The decision itself said 0.025 / 5 (decided, OD-48; Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 7)); 0.025 / (K − 1) equals it for Fast-dLLM v2 (K = 6). The K table is below.

**K per model (Q3a.4):** derived from the applicability table of `decisions/01` §5; a default equal to another listed planner is counted once.

| Model | Planners | K | Note |
|---|---|---|---|
| Fast-dLLM v2 | threshold (model default), top-k, factor, EB-Sampler, PARD, DUS | 6 | DUS applicability with sub-block 8 is unknown; if it does not apply, K = 5 |
| LLaDA | top-k (low-confidence schedule is the model default), factor, EB-Sampler, DUS | 4 | — |
| Dream (tier 2) | top-k (entropy schedule is the model default), factor, EB-Sampler, DUS | 4 | — |
| Nemotron (tier 2) | as Fast-dLLM v2 | — | — |
- **Yes (unique best):** at a cost level, the fixed top planner is "top ahead" of every other planner that reaches that level (one-sided test, α as in Q3a.4), so the level's label is "unique best". **No (not unique best):** at least one other planner is "tied within δ" or "inconclusive" at that level. "Tied within δ" for every other planner means the top planner's margin is inside ±δ at that level. A planner that does not reach a level has no label there ("not reached").
- **Plan change:** the Spanish-best planner at each level is the baseline Stage 2 must beat in Spanish; "tied" → no published planner is preferred in Spanish at that cost; "inconclusive" → no claim at that level.
- Style sources: Sakurai 2610.31576; Fast-dLLM v2 Fig. 4.

### T3a.3. Forwards to reach a fraction of k = 1 quality, and Spanish regret

| Model | Benchmark | Planner (`planner_count_rule`, `planner_grouping_rule`, or `planner_published_name`) | Lang | Forwards per word to reach 90% of k = 1 score | 95% | 98% | Level label at c₁ / c₂ (§2.2 and Q3a.4) | English-chosen at c₁ / c₂ | Spanish regret R at c₁ [CI95] | R at c₂ [CI95] | Q3a.5 label |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fast-dLLM v2 | MGSM | model default | es | | | | | | | | |
| | | top-k | es | | | | | | | | |
| | | `threshold` | es | | | | | | | | |
| | | `factor` | es | | | | | | | | |
| | | EB-Sampler (`published-only`) | es | | | | | | | | |
| | | PARD (`published-only`) | es | | | | | | | | |
| | | DUS (if applicable; `published-only`) | es | | | | | | | | |
| | | (each planner) | en | | | | | | — | — | — |
| Fast-dLLM v2 | FLORES, IFEval | (as above) | es / en | | | | | | | | |
| LLaDA | MGSM, FLORES | default, top-k, `factor`, EB-Sampler, DUS | es / en | | | | | | | | |

Definition of "forwards to reach X%": the smallest measured forwards per word, among the planner's points, whose score is ≥ X% of that language's k = 1 score, with no interpolation (Sakurai Table 27 definition, reported by agent, unverified); "not reached" otherwise.

Q3a.5 English cost level: a cost level is defined by top-k with k = 2 or k = 4 (the anchor cells); the English level of each cell is its English forwards per word of the same top-k cell [`preregistration.md` Q3a.5; OD-49]. Regret R = S_es(p*_es) − S_es(p*_en). The planner choices p*_es and p*_en are fixed from the full sample and are not re-selected in resamples (decided, OD-83, Ciro, 2026-11-02 (`reviews/2026-11-02-proposals/01-ciro-decisions.md`, item 8)), so R can be negative.

- **Answers:** Q3a.4 (reach columns and level labels), Q3a.5 (regret columns).
- **Yes (Q3a.5 "carries over"):** the 95th percentile of R is below δ. **No ("does not carry over"):** the 5th percentile of R is above 0 and R̂ ≥ δ. **Inconclusive:** otherwise. The labels are exclusive, in that order.
- **Plan change:** "carries over" → English rankings usable in Spanish at these costs; "does not carry over" → Stage 2 tunes and ranks planners in Spanish. MGSM regrets will mostly read "inconclusive" at n = 250 (a property of n, `preregistration.md` §3.3).
- Style source: Sakurai Table 27.

---

## E3b: what gets committed together

### F3b.1. Forest plot at k = 4

- **Title:** "Paired difference of each grouping arm vs co-reveal at top-k k = 4: broken words per 100 words and score, Spanish and English"
- **y (rows):** arms: `one-per-word`, `random-paced`, no-adjacent-pair, shifted-boundary placebo (tier 1); `word-serial`, `word-gated`, DUS, SetCommit (selection only), PARD (tier 2, when run); one row group per benchmark.
- **x (left column):** arm − `co-reveal`, broken words per 100 words, with CI95; vertical line at 0 and a shaded band at ±1.
- **x (right column):** arm − `co-reveal`, score (pp or chrF++), with CI95; a dashed line at −δ (the guard margin).
- **Encodings:** color = language (es, en); the Q3b.2 contrasts (`one-per-word` vs each control) shown as bracketed differences on the right margin with their labels.
- **Legend:** language; arm; band at ±1 (broken words); dashed line at −δ (guard); bracket = Q3b.2 contrast.
- **Panels:** one panel per model family (block: Fast-dLLM v2; full canvas: LLaDA; Dream in tier 2), never pooled.
- **Answers:** Q3b.1, Q3b.2, Q3b.3.
- **Q3b.1 labels** (Δ = BW(`one-per-word`) − BW(`co-reveal`); the guard is per `preregistration.md` Q3b.1, three states per guard benchmark, unadjusted, combined across guards). The printed label is one of: **Yes, guard passed** (adoption candidate: Δ Yes and the 5th percentile of the score difference > −δ on every guard benchmark); **Yes, quality harm shown** (Δ Yes and, on some guard benchmark, the 95th percentile < −δ: not adopted); **Yes, guard not shown** (Δ Yes; the guard is neither passed nor shown to fail: not adopted, with no quality claim and no cost claim; decided, OD-52); **No**, or **No (effect below δ)** when Δ's CI90 lies inside ±1 (the guard is not evaluated); **Reverse**; **Inconclusive**.
- **Q3b.2 labels** (Δ_adj = BW(`one-per-word`) − BW(no-adjacent-pair); Δ_plc = BW(`one-per-word`) − BW(shifted-boundary placebo); Holm m = 8; δ = 1), in this order [OD-53]: **No (adjacency)** if CI90 of Δ_adj ⊂ (−1, +1) (the note "placebo also differs" is added when Δ_plc is Yes); **No (any boundary-like constraint)** if CI90 of Δ_plc ⊂ (−1, +1); **Reverse** if Δ_adj or Δ_plc is Reverse after Holm (naming the contrast); **Yes (word identity matters beyond adjacency)** if both are Yes; **Inconclusive** otherwise.
- **Q3b.3 labels:** the DiD of the `one-per-word` reduction, es minus en, with the §2.2 labels (Yes: the es reduction is larger, Holm-adjusted p < 0.05; No: CI90 inside ±1). The SD uses ρ = 0.3–0.5 (OD-75).
- **Yes (Q3b.1, "passed"):** in es, `one-per-word`'s broken-word CI95 is entirely below 0 (Holm-adjusted p < 0.05) and its score guard passes on every guard benchmark. **No:** its broken-word CI90 lies inside ±1.
- **Yes (Q3b.2):** `one-per-word` lies below both no-adjacent-pair and the placebo (Holm). **No (adjacency):** `one-per-word` vs no-adjacent-pair lies inside ±1.
- **Yes (Q3b.3):** the `one-per-word` reduction is larger in es than in en. **No:** inside ±1.
- **Plan change:** Q3b.1 "Yes, guard passed" plus Q3b.2 "Yes" → build word-aware planners (tier 2) for Stage 2; Q3b.2 "No (adjacency)" → Stage 2 uses generic anti-adjacency planners; Q3b.1 "Yes, quality harm shown" → the word rule is not adopted; Q3b.1 "Yes, guard not shown" → not adopted; no quality claim, no cost claim (decided, OD-52); Q3b.1 "No" → tier-2 word rules deprioritized. The en column stays empty until the English arms (tier 2) run [proposed priority, OD-50].
- Style source: reviewer E3.

### T3b.1. Arm validity

| Model | Arm (`planner_grouping_rule`) | Lang | Benchmark | `tpf_content` (realized) | `tpf_raw` (realized) | Shortfall rate (`shortfall_steps` ÷ `steps_total`) | Mean shortfall positions per item (`shortfall_positions`) | Extra forward passes from the shortfall (`nfe_total` of the arm − `nfe_total` of `co-reveal`) [CI95] | Note |
|---|---|---|---|---|---|---|---|---|---|
| Fast-dLLM v2 | `co-reveal` | es | MGSM / IFEval | | | 0 by construction | 0 | 0 (reference) | |
| Fast-dLLM v2 | `one-per-word` | es | MGSM / IFEval | | | | | | |
| Fast-dLLM v2 | `random-paced` | es | MGSM / IFEval | | | | | | |
| Fast-dLLM v2 | no-adjacent-pair | es | MGSM / IFEval | | | | | | |
| Fast-dLLM v2 | shifted-boundary placebo | es | MGSM / IFEval | | | | | | |
| LLaDA | (same arms) | es | MGSM / FLORES | | | | | | |
| (English rows, tier 2) | | en | | | | | | | |

- **Answers:** validity of E3b (no decision rule).
- **Yes / no reading:** an arm whose realized `tpf_content` is far below 4 or whose extra forward passes are large changes cost as well as grouping; its Q3b rows are read with that caveat. Shortfall rule: reveal fewer and report [decided: option A].
- **Plan change:** none automatic; a large shortfall is reported next to every Q3b result for that arm.
- Style source: reviewer E3.

### T3b.2. Qualitative examples (for the paper; no decision value)

Columns are the fields of `bw_detail` (one list entry per broken word; `results-schema.md` column `bw_detail`), with the item and arm fields of the row.

| Model (`model_key`) | Arm (`planner_grouping_rule`) | Lang | Item id (`item_id`) | Broken word (`bw_detail.word`) | Intended word (`bw_detail.label`, annotator) | Pieces (`bw_detail.pieces`) | Commit forward of each piece (`bw_detail.commit_fwd`) | Pieces committed in the same forward? (`bw_detail.same_forward`) | Subtype (`bw_detail.subtype`) |
|---|---|---|---|---|---|---|---|---|---|
| | | | | | | | | | |
| | | | | | | | | | |
| | | | | | | | | | |

Selection rule [proposed: spec-writer]: up to 3 examples per model × arm × language, drawn at random (fixed seed) from the human-labelled broken words (`bw_detail.label` not null), not picked by hand.

- **Answers:** illustration only.
- **Yes / no reading:** none. The table is an illustration of broken-word examples, with no yes or no reading.
- **Plan change:** none.
- Style source: ITA 2610.16516.
