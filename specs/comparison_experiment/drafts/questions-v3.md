# Experiment questions, draft v3 (orchestrator phase of issue #14)

> **Status:** draft by the orchestrating agent (Claude Code), 2026-10-31. It folds in two independent reviews of v1 (`review-e0-e2-v1.md`, `review-e3-v1.md`), an advisor pass, and the human's instructions so far:
> - compare dLLMs at their usual settings;
> - E2 tells the full quality/speed/cost story;
> - E3a compares published planners, not only a τ/k sweep;
> - everything runs on Google Cloud L4 VMs;
> - concrete questions.
>
> **Not approved by the human.** Values marked [proposed] need sign-off. Research behind it: `vault/10-research/investigations/2026-10-31-experiment-spec-research.md`. Labels: [S] sourced, [H] hypothesis, [U] unknown.

Order of experiments: E0 → E2 → E3a → E3b. E2's quality part and E3a share one grid of runs; E2's timing part waits for the harness timing mode.

## 1. Shared rules

### Hardware
- Google Cloud L4 24 GB, bf16. Record GPU exclusivity on every timed run. A larger GPU is used only if a question cannot be answered on the L4, and the upgrade is recorded.
- AGENTS.md still says "shared 4090"; update it via PR.

### Generation
- **Token cap L.** One cap per model × benchmark, identical in Spanish (es) and English (en), chosen so that Spanish truncation stays below 1% [proposed]. The truncation rate is reported. Never set budgets per language: on full-canvas models steps = L, so a longer Spanish budget gives more forward passes by construction.
- **Block length** is fixed and stated per model. Fast-dLLM v2 uses 32 with sub-block 8. For LLaDA and Dream (official block 32 or full canvas), the choice is still open (decision for point 3).
- **Ordering score** (confidence, margin, entropy) is fixed within each comparison and stated. It is the model's default unless the arm changes it.
- **Decoding** is greedy for every model and AR. Dream is open (point 3): the authors' eval recipe samples at T 0.1, top-p 0.9 with entropy order (`eval_instruct/eval.sh`, see `vault/10-research/models/dream-7b.md`), while the harness default is T 0. If Dream samples, every cell uses the same seed per item.

### Reference cells
- **Anchor:** each dLLM's lowest-parallelism setting. That is threshold 1.0 for Fast-dLLM v2, and steps = L for LLaDA, Dream and the MDLM. It is the setting at which the authors report quality.
- **Operating point:** each dLLM's documented default, fixed per model with a source in point 3. For Dream, operating point = anchor. LLaDA and Dream have no fast setting in our harness, because Fast-dLLM v1's cache is not implemented.

### Measures
- **Tokens per forward (TPF):** committed tokens / forward passes, both counted in the loop. Report it on content tokens (before the first EOS) and raw.
- **Per item vs per word.** Speed and cost are reported per item and per output word. Spanish-vs-English contrasts use per-item measures on parallel items, because the same content takes a different number of words in each language. Per word is used for throughput and for pairs whose tokenizers differ.
- **Word:** a maximal run of letters (`\p{L}+`). Digit runs and punctuation are separate classes, outside the broken-word counts.
- **MGSM primary score:** lenient last-number extraction. Strict extraction and the parse-failure rate are reported per language and cell.
- **MMLU-ProX** is used with chain-of-thought (CoT) only.
- **FLORES:** the output language is the condition (en→es gives Spanish output, es→en gives English output). The input language flips with it, which is a stated confound in every FLORES contrast.
- **Broken-word rate:** broken words per 100 alphabetic words, split into out-of-vocabulary (OOV) candidate, splice and adjacent duplicate. It feeds a decision only after precision and recall ≥ 0.80 per language against human labels, with the English lexicon and exclusions defined.
- **Language fidelity:** line-level pass rate (Language Confusion Benchmark, fastText).

### Statistics
- **Smallest effect that matters, fixed now** [proposed]:
  - 5 pp accuracy;
  - 2 chrF++;
  - 1 broken word per 100 words;
  - 10% on forward-pass or time ratios.
- **Pilot:** a held-out split of 50 items per benchmark, excluded from the main analysis. It is used only to estimate variance and time per generation, and to tune τ where an arm needs it.
- **"Cannot decide No":** reported for a benchmark where n cannot reach the smallest effect that matters.
- **Primary outcome and multiplicity:** one primary outcome per question. Holm correction over model × benchmark on the primary outcome. Everything else is descriptive.
- **Decision outcomes:**
  - "Yes": the Holm-adjusted 95% paired bootstrap CI over items (10,000 resamples) excludes 0 in the stated direction.
  - "No": the 90% CI is inside ±δ (equivalence test).
  - "Reverse": the CI excludes 0 in the other direction.
  - "Inconclusive": anything else.
- **Null cell:** an anchor-vs-anchor rerun on the L4 gives the noise floor.

## 2. E0. Tokenization and pipeline validity (VM CPU, except Q0.3)

- **Q0.1 (descriptive)** For each tokenizer, what fraction of alphabetic words is encoded as two or more tokens, and what are tokens per word?
  - It is measured on the FLORES devtest es/en references and on AR anchor outputs per benchmark.
  - It replaces the "49.1% vs 5.4%" figure that today is only cited from a project document.
- **Q0.2** Does each dLLM–AR pair produce identical token ids for every benchmark text, special tokens excluded?
  - If not, only per-word metrics are compared for that pair.
- **Q0.3 Reproduction gate (GPU, cheap)** Does each dLLM's MGSM-en score at its anchor fall within X pp [proposed 5] of the authors' reported GSM8K score?
  - MGSM-en is the first 250 items of the GSM8K test set. Differences in shots and length are stated.
  - If no, the pipeline is suspect and nothing downstream runs for that model until it is explained.

## 3. E2. dLLM vs AR: quality, speed and cost, es vs en

- **Q2.1 Does each dLLM lose more against its AR counterpart in Spanish than in English?**
  - **Contrast:** per item, D = (dLLM − AR)_es − (dLLM − AR)_en, at the dLLM's operating point.
  - **Decomposition:** the same contrast at the anchor. The difference between the two splits the Spanish gap into a part that exists without parallel decoding and a part that parallel decoding adds.
  - **Primary outcomes:** MMLU-ProX (CoT) and FLORES chrF++, the latter with its direction confound. MGSM and IFEval are descriptive here: MGSM's smallest detectable effect is about 7–15 pp.
  - **Secondary:** language fidelity, broken words, LanguageTool errors (within-language deltas only), output words per item (verbosity).
  - **Gate:** a dLLM whose Spanish score at the operating point is below a floor fixed now [proposed: below 50% of its AR's Spanish score, or within 5 pp of chance] does not go on to E3 for that benchmark.
- **Q2.2 Does a dLLM with an adaptive count rule need more forward passes per item in Spanish than in English, on the same MGSM items?**
  - Cells: Fast-dLLM v2 at threshold 0.9, and the threshold cells of the other dLLMs.
  - Outcome: per item, log(forwards)_es − log(forwards)_en, with δ = ±10%.
  - Also reported: the decomposition tokens per word × forwards per token. This tests Fayyaz et al.'s "double tax" with English as a measured condition; Fayyaz measured only target languages translated from English.
- **Q2.3 At batch 1, is the dLLM faster per item than its AR, and is that speedup smaller in Spanish?**
  - Both models run in the same loop in timing mode; HF `generate` is a reference for the AR.
  - Outcome: per item, log(dLLM seconds / AR seconds) at the operating point, per language. Secondary: the es − en difference of that log ratio.
  - Reported at every point of the quality-vs-cost curve: p50/p95 seconds per item, seconds per output word, words/s, tokens/s, analytic FLOPs per output word, peak memory.
  - Scope: the timing sweep over the whole grid runs for Fast-dLLM v2 only.
- **Q2.4 On the L4, at what batch size does the AR's throughput overtake Fast-dLLM v2's, and does that differ by language?**
  - Setup: Fast-dLLM v2 7B at threshold 0.9 with the sub-block cache on and off, against Qwen2.5-7B-Instruct. MGSM and FLORES, es and en, B from 1 to 64 or OOM, both models running to their stop token, at least 3 timing repeats.
  - Outcome: a crossover band in words/s.
  - What the papers report:
    - Peng et al.: the dLLM wins only at B ≤ 2–4, with generation forced to a fixed length.
    - Fast-dLLM v2: the dLLM is ahead up to B = 64, with the sub-block cache.
    - Kim et al.: at one token per step, the dLLM never overtakes the AR.
  - Full-canvas models: B ≤ 4 as a check only. A full sweep needs an 80 GB GPU [H].
- **Q2.5 Stragglers (descriptive).** Forward passes lost because a static batch waits for its slowest sequence, for the dLLM and the AR, es vs en.
  - First estimated from batch-1 traces; for Fast-dLLM v2, summing the per-block maximum, since blocks advance in lockstep. Then measured.
- **Q2.6 Harness validity gate.** In each loop (dLLM, AR), what share of wall time is forward-pass kernel time?
  - If the dLLM share is below a fixed bar [proposed 70%], speed results are labelled "loop-overhead-bound" until the loop is optimized.
  - For reference, the serving paper measured 24% for LLaDA + D2F.
- **Q2.7 Scope decision (not an experiment).** How strong is the AR baseline: HF `generate`, our loop with KV cache, an optimized engine, or speculative decoding? Issue #12 accepts "out of scope" with a reason.
- **Q2.8 (only if Nemotron-Labs-Diffusion is added)** Same weights, AR mode vs diffusion mode, es vs en: the only contrast that isolates the decoding paradigm.

## 4. E3a. Parallelism and published planners, es vs en

### E3a-1. Amount of parallelism (fixed-k top-k: exposure equal by construction)
k ∈ {1 (anchor), 2, 4, 8}, model default order, fixed L and block. Primary cell k = 4, plus a pre-specified slope against log k.

- **Q3a.1 Does committing k tokens per step lower the score more in Spanish than in English, relative to each language's own anchor?**
  - Contrast: per item, DiD = (score_es(k) − score_es(anchor)) − (score_en(k) − score_en(anchor)), per model.
  - Benchmarks: MGSM (lenient), IFEval, FLORES chrF++.
  - Outcomes: "Yes" if the DiD is below 0, "No" if it is within ±δ.
  - Check: whether the answer changes when parallelism is matched per word instead of per token.
- **Q3a.2 Does the broken-word rate rise more with k in Spanish than in English?** The same DiD on broken words per 100 words, k = 4 vs anchor.
  - This generalizes H-001 to standard benchmarks with an English control.
  - The within-run comparison of co-committed vs separately committed words stays descriptive: it selects on confidence.
- **Q3a.3 Exposure gate for E3b.** At the operating point, what share of generated Spanish multi-token words had their pieces committed in the same forward pass? The share crossing a block or sub-block edge is reported alongside.
  - E3b runs for a model only if Spanish exposure ≥ X% [proposed 10%].

### E3a-2. Published planners at matched cost (the Stage 2 comparison)
Each applicable planner (table in §6) runs at 2–3 budget points per model. Results are curves of quality against forwards per word (and seconds per item once timing exists), es and en.

- **Q3a.4 In Spanish, which planner gives the highest score at each forwards-per-word level?**
  - Decided per cost level as "best" or "tied within δ".
- **Q3a.5 Does choosing the planner on English cost anything in Spanish?**
  - Outcome: Spanish regret = Spanish score of the Spanish-best planner − Spanish score of the English-chosen planner, at a common forwards range with interpolation. The selection step is inside the bootstrap.
  - Equivalence within δ means published English rankings carry over.

### Descriptive in every E3a cell
- Parse-failure rate (es vs en).
- Language fidelity vs k.
- Null-cell noise floor.

## 5. E3b. What gets committed together (fixed top-k, k = 4; counts matched except for a reported shortfall)

### Arms
- **Tier 1:**
  - `co-reveal` (reference);
  - `one-per-word` (primary word arm);
  - `random-paced`: same candidate pool as `co-reveal`, same count as `one-per-word`, dropped positions chosen at random; an active control, not a placebo [S: random grouping can beat confidence grouping, 2608.25505 §6.2; ParallelBench];
  - **no-adjacent-pair**: a word-agnostic adjacency rule;
  - **shifted-boundary placebo**: `one-per-word` applied to fake word boundaries with the same piece-count distribution.
- **Tier 2:**
  - `word-serial` and `word-gated`;
  - DUS dilation;
  - SetCommit, selection only;
  - PARD static leftmost-k.
- **Tier 3:** LSP; the Learn2PD public checkpoint (LLaDA only).
- **Backlog:** remasking (CoDR, ReMDM). It needs revocable commits, a change to the shared planner interface.

### Rules
- **Shortfall rule (decision for the human).** When fewer than k positions are eligible, does the step reveal fewer (NFE then depends on the planner) or fill with other positions (that changes the planner)? It is listed in `open-questions.md`. Proposed: reveal fewer and report the shortfall and NFE.
- **Threshold variant (secondary):** forwards to reach 95% of each language's anchor score, with τ tuned on the pilot split.
- **Stratification:** results are stratified by model family (block vs full canvas), never pooled.

### Questions
- **Q3b.1 In Spanish at k = 4, does `one-per-word` produce fewer broken words per 100 words than `co-reveal`,** with MGSM (lenient) and IFEval non-inferior within δ?
- **Q3b.2 Is that reduction larger than the reductions from `no-adjacent-pair` and from the shifted-boundary placebo?**
  - If yes, word identity matters beyond adjacency.
  - If no, the effect is generic anti-adjacency, already known from DUS and SetCommit.
- **Q3b.3 (tier 2) Is the `one-per-word` reduction larger in Spanish than in English?** Broken words only.

## 6. Planners and where each applies

| Planner | Changes | Fast-dLLM v2 (block) | LLaDA | Dream | Tier | In harness | Why |
|---|---|---|---|---|---|---|---|
| Model default | — | threshold 0.9 | low-confidence top-k schedule | entropy top-k schedule | 1 | yes | operating point |
| top-k, k ∈ {1,2,4,8} | count | yes | yes | yes | 1 | yes | standard parallelism axis (ParallelBench) |
| top-k, random order | order | yes | yes | yes | 2 | no | control; beats confidence on dependent tokens (ParallelBench) |
| Fast-dLLM threshold τ | count | yes | yes | needs a confidence order (`threshold` refuses model-specific scores) | 1 | yes | most-used baseline |
| Fast-dLLM factor | count | yes | yes | yes | 1 | no | cheap; 1.4–1.5× threshold throughput for 1–3 pts (Fast-dLLM Table 11) |
| EB-Sampler | count | yes [S via 2607.24306] | yes | yes | 1 | no | second most-used baseline |
| PARD | grouping (contiguous prefix) | yes | no (tested on block models) | no | 1 in E3a-2, 2 in E3b | no | v2 HumanEval 64.6 → 71.3 (to recheck in the PDF) |
| DUS | count + anti-adjacency | [U] with sub-block 8 | yes | yes | 1 in E3a-2, 2 in E3b | no | fixed schedule; below threshold in ParallelBench |
| `one-per-word`, `word-serial`, `word-gated`, `random-paced` | grouping | yes | yes | yes (no offsets in Dream's slow tokenizer, [[open-questions]]) | 1 / 2 | no | our hypothesis |
| no-adjacent-pair, shifted-boundary placebo | grouping control | yes | yes | yes | 1 | no | separates word identity from adjacency |
| SetCommit (selection) | grouping (soft anti-adjacency) | [U] | yes | yes | 2 | no | +3.5–5.4 pp at 32 NFE (Table 2) |
| LSP | prefix cut at delimiters | [U] | yes | yes | 3 | no | closest to `word-gated`; adaptive block, cannot match counts |
| Learn2PD | learned count | no | checkpoint | no | 3 | no | only learned planner with a public checkpoint |
| CoDR, ReMDM | remasking | conflicts with prefix cache | yes | yes | backlog | no | needs interface change |

**Excluded:**
- Needs training: dSpark, D2F, UPO, dUltra, TIPS, ADJUST, CoDD.
- Learned, Jazbec et al.: only if checkpoints exist [U].
- Extra forwards break NFE matching: RPS, LookUM, DARD, APD (needs an AR verifier).
- Model-specific: OBA (uniform-state DiffusionGemma); PACE (conflicts with v2's trained blocks).
- Theory only: 2603.22248, 2608.13520, 2608.23554.
- Separate axis ("when to stop"): early exit, Prophet and C⁴. Prophet does not apply to FLORES or IFEval.

## 7. Cost, order, and what each result makes unnecessary

### Rough cost model
[H: time per generation = base × (L/256) / TPF. base = the `bench/plan.py` fallbacks: Fast-dLLM v2 7B 45 s, LLaDA 25 s, Dream 37 s; only Dream is measured. TPF guesses: k fixed → k; τ 0.9 → 2.5; τ 0.7 → 3.5; others → 3. L = 512 for MGSM, IFEval and MMLU-ProX; 128 for FLORES. FLORES subsampled to 300 sentences per direction.]

Generations per cell, both languages: MGSM 500, IFEval 1082, FLORES 600, MMLU-ProX 1316.

| Block | Fast-dLLM v2 7B | LLaDA | Other |
|---|---|---|---|
| E3a-1 (k = 1, 2, 4, 8; MGSM + IFEval + FLORES) | 81 h | 45 h | |
| E3a-2 (7–8 planner cells; MGSM + IFEval) | 106 h | 52 h | |
| E3b (4 new arms at k = 4) | 43 h | 24 h | |
| E2 extra: MMLU-ProX dLLM cells; Dream anchor on 4 benchmarks | | | 132 h |
| E2: AR runs (3 models × 4 benchmarks, ~13 s per 256 tokens [H]) | | | 66 h |
| **Total** | | | **≈ 550 h** |

**Credits.** About 260–280 L4-hours across the team's 4 × 50 USD [H]. So **tier 1 does not fit as written**, even before E2 timing runs. The real time per generation is unknown until the pilot. The constants are pessimistic for trace mode (which syncs every forward) and may be off either way.

### Priority order
Runs top to bottom. After the pilot, recompute with `bench.py plan` and cut from the bottom.
1. E0 (CPU), the pilot, and Q0.3 (reproduction gate).
2. E2 Q2.1 at the anchor and the operating point (quality, all dLLMs plus ARs), and Q2.2.
3. E3a-1 (Fast-dLLM v2 7B, LLaDA) and Q3a.3 (exposure).
4. E3b tier-1 arms, only where the gates pass.
5. E3a-2 on Fast-dLLM v2 7B. LLaDA follows if the budget allows.
6. E2 timing (Q2.3, Q2.6, Q2.4) once the harness timing mode and batched decoding exist.
7. Tier 2: Dream in E3; MMLU-ProX in E3; Q3b.3; tier-2 arms; Q2.5 measured; SDAR or Nemotron.

### Results that make later runs unnecessary
- Q0.3 fails → that model stops.
- Q2.1 gate fails → the model is out of E3 for that benchmark.
- Q3a.3 exposure < X% → no E3b for that model.
- Q3a.1 and Q3a.2 both "No" → E3b loses its Spanish motivation. It then becomes a generic anti-adjacency study, or is dropped.
- Q2.6 fails → no speed claims until the loop is optimized.

## 8. Human steps (issue #14)

- **Freeze datasets and revisions:** MGSM, IFEval/IFEval_es, MMLU-ProX lite, FLORES+ (gated: needs HF access).
- **Broken-word labels, es and en:**
  - flagged items, to measure precision;
  - a random sample, to measure recall.

  Owner to be assigned. Today there are 0 of 50 Spanish labels and no English sheet.
- **Check a sample of the numbers the agents took from papers.** Owner to be assigned.
- **Approve every [proposed] threshold before any main run:** δ, gates, truncation cap, kernel-share bar, exposure X.
- **Decide** Dream decoding, LLaDA/Dream block length, the shortfall rule, GPU budget and upgrade, and whether H-001 moves to standard benchmarks.

## 9. Relation to H-001

Q3a.2 and Q3b.1 cover H-001's main contrast on standard parallel benchmarks with an English control. H-001's draft preregistration (Ciro's) uses `datasets/es-handwritten-v1.jsonl`, which is Spanish-only and agent-written. Proposal: H-001 moves to the standard benchmarks, and es-handwritten becomes exploratory. This is pending the human's decision.
