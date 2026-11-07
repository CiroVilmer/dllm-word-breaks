# Comparison experiment: experiments and the questions they answer (decision point 1)

> Orchestrator phase of GitHub issue #14. These decisions and questions feed the one-shot spec-writer prompt, and the spec-writer writes the full spec from them.
>
> - **Created:** 2026-11-01 by Claude Code from the session with Ciro.
> - **Research behind it:** `vault/10-research/investigations/2026-10-31-experiment-spec-research.md`.
> - **Drafts and the two reviews:** `../drafts/`.
>
> **Status labels:**
> - **[decided: Ciro, date]**: approved by the human in the session.
> - **[pending]**: explained to the human, no answer yet.
> - **[agent's call]**: chosen by the agent within an approved decision, for the human to check.
> - **[proposed]**: a value the agent proposes, not yet approved.
>
> Only [decided] items are decisions. No other team member has reviewed this file.

## 1. Scope

- **Subject:** masked diffusion LLMs (dLLMs) and their decoding planners, in Spanish (es) vs English (en), compared with autoregressive (AR) models of the same family or size. [decided: Ciro, 2026-10-31]
- **Hardware:** every measurement runs on Google Cloud VMs with an NVIDIA L4 24 GB, never on a personal laptop. A larger GPU can be requested if a question needs it. [decided: Ciro, 2026-10-31]
- **Configurations:** dLLMs are compared at the settings people actually use. [decided: Ciro, 2026-10-31]
  - **Correction, 2026-11-02:** an earlier version of this file also marked as decided that one-token-per-step runs are kept as the reference end of each curve. That was the agent's proposal, not an explicit approval.
  - Ciro then said he sees no value in reference runs, because the comparison is AR vs dLLMs as used in real life. So they are dropped from E2 [decided: Ciro, 2026-11-02].
  - E3a keeps k = 1 as one point of its sweep [decided: Ciro, 2026-11-02] (see E3a-1).
- **E2 tells the full story.** It reports quality, speed and cost together, at several batch sizes. It does not reduce to one number or only to "at equal quality". [decided: Ciro, 2026-10-31]
- **Pairing dLLM vs AR is allowed.** Ciro removed the `ARCHITECTURE.md` rule that forbade pairing a dLLM cell with an AR cell; the READMEs were updated to match. [decided: Ciro, 2026-11-02]
- **Phrasing.** Every question names the model, benchmark, language, measured quantity, comparison, and what result means yes or no. [decided: Ciro, 2026-10-31]

## 2. Experiments and order

E0 → E2 → E3a → E3b. [decided: Ciro, 2026-10-31]

| Experiment | What it compares | Status |
|---|---|---|
| E0 | Tokenization of Spanish vs English, per tokenizer | [decided: Ciro, 2026-11-01] |
| ~~E1~~ | ~~dLLM at one token per step vs its AR~~ | **Removed** [decided: Ciro, 2026-10-31]. One token per step is not how dLLMs are used. The question it answered (how much converting a model to diffusion changes quality) changes no planner decision. |
| E2 | dLLM vs AR: quality, speed and cost, es vs en | [decided: Ciro, 2026-11-01] |
| E3a | Amount of parallelism, and published planners compared at matched cost, es vs en | [decided: Ciro, 2026-11-01] |
| E3b | What gets committed together: word-level grouping vs co-reveal and controls | [decided: Ciro, 2026-11-01] |

E2's quality part and E3a run on one shared grid of runs. E2's timing part waits for the harness timing mode and for batched dLLM decoding (`vault/10-research/investigations/2026-10-31-harness-cost-metrics-audit.md`).

## 3. Terms used in the questions

- **Reference cell (E3a only):** the k = 1 point of the E3a sweep, i.e. one token per step in the same model. E2 has no reference runs (decided 2026-11-02). For LLaDA and Dream this point is also their authors' documented default.
- **Operating point / primary point:** the single speed point per dLLM used for E2's decision rules, defined in `03-models.md` §2: τ = 0.9 for Fast-dLLM v2 and Nemotron, 2 tokens per step for LLaDA and Dream [decided: Ciro, 2026-11-02].
- **Tokens per forward (TPF):** committed tokens / forward passes, both counted in the decode loop.
- **Broken-word rate:** broken words per 100 words (out-of-vocabulary candidate, splice, adjacent duplicate). It feeds a decision only after validation against human labels in both languages (decision point 2).
- **es / en on FLORES:** the output language. en→es gives Spanish output, es→en gives English output, so the input language flips with it.

## 4. Questions

### E0. Tokenization

- **Q0.1 [decided: Ciro, 2026-11-01] (descriptive).** For each tokenizer used by our models, what percentage of Spanish and of English words is encoded as two or more tokens, and how many tokens per word?
  - It is measured on the FLORES devtest references and on the AR models' outputs on each benchmark.
  - It replaces the cited "49.1% vs 5.4%" figure with our own measurement.
- ~~**Q0.2**~~ **Removed as an experiment; kept as a stated caveat** [decided: Ciro, 2026-11-02].
  - **What it would have checked:** whether each dLLM–AR pair encodes text into identical token ids.
  - **Decision:**
    - dLLM vs AR **is compared per token**, which is the counting unit the papers use, as well as per item and per word.
    - The spec states that per-token figures assume similar tokenizations. That holds for the Qwen-derived pairs, while LLaDA and Llama-3 use different tokenizers.
    - Q0.1's fertility per tokenizer is the check: unless it shows a large difference within a pair, per-token comparison stands. If it does, that pair is flagged.
- ~~**Q0.3**~~ **Removed** [decided: Ciro, 2026-11-01]. The proposed check compared our MGSM-en score at the reference cell with the authors' published GSM8K score. Ciro's reasons: it already evaluates benchmarks inside the tokenization stage, and it compares nothing within our design.

### E2. dLLM vs AR: quality, speed and cost, es vs en

- **Q2.1 [decided: Ciro, 2026-11-01].** On MMLU-ProX (chain-of-thought) and FLORES, is the score difference dLLM − AR more negative in Spanish than in English, with the dLLM at its operating point?
  - **Contrast:** per item, (dLLM − AR)_es − (dLLM − AR)_en.
  - ~~**Second measurement:** the same contrast at the dLLM's reference cell.~~ **Dropped** [decided: Ciro, 2026-11-02]: E2 compares only real-use configurations.
  - **Outcomes:**
    - Yes: the confidence interval is entirely below 0.
    - No: it lies within a margin fixed in advance.
    - Reverse: it is entirely above 0.
  - **Descriptive only:**
    - MGSM and IFEval: with 250 MGSM items, only gaps of about 7–15 points are detectable. [hypothesis: reviewer's arithmetic]
    - Language fidelity, broken words, grammar errors, and output words per item.
  - **Gate:** a dLLM whose Spanish score at the operating point falls below a floor fixed in advance does not go on to E3 for that benchmark.
- **Q2.2 [decided: Ciro, 2026-11-01].** On the same MGSM problems, does a dLLM with an adaptive count rule (Fast-dLLM v2 at threshold 0.9, and the threshold cells of the other dLLMs) need more forward passes per problem in Spanish than in English?
  - **Scope of the decision rule** [decided: Ciro, 2026-11-02, spec session]: only the threshold models, Fast-dLLM v2 and Nemotron (if its gate passes), both at τ = 0.9.
    - LLaDA and Dream run in full diffusion with a fixed number of tokens per step. Their forward passes per item are cap / k in both languages, so Q2.2 would answer "no" by construction. [sourced: our harness runs full-diffusion profiles until no mask is left, `runs/profiles.py:303,315,329` (`early_exit=False`) and `decoding/stop.py:32-38`; the official LLaDA `generate()` and Dream `_sample` also run all steps with no EOS check, via subagent WebFetch summary, 2026-11-02, not checked line by line]
    - For LLaDA and Dream, forward passes per output word, es vs en, are reported as descriptive only.
    - No author documents an adaptive count rule under full diffusion with results; Jazbec et al. 2512.09106 (App. J, Tables 2 and 4) report that Fast-dLLM's threshold collapses outside semi-AR blocks. [sourced via subagent]
  - **Also reported:** the decomposition into tokens per word × forward passes per token.
  - **Why:** it tests the "double multilingual tax" of Fayyaz et al. (2610.25835) with English as a measured condition. In their 25-language run English is only the source language, so it has no measured cost (Fig. D.1); they do generate English elsewhere, e.g. WMT23 de→en (§2). [Erratum 2026-11-02, spec review R3: this line first said "They had no English output".]
- **Q2.3 [decided: Ciro, 2026-11-01].** At batch 1, does the dLLM take less time per item than its AR, and is that speedup smaller in Spanish than in English?
  - **Reported at every point of each dLLM's quality-vs-cost curve:** p50 and p95 seconds per item, seconds per output word, words/s, tokens/s, analytic FLOPs per output word, peak memory.
  - **Pairs:** Fast-dLLM v2 vs Qwen2.5-7B, LLaDA vs Llama-3-8B, Dream vs Qwen2.5-7B, and Nemotron diffusion vs AR mode if its gate passes. Dream is timed at batch 1 (Q2.3) and also gets the batch sweep (Q2.4) [decided: Ciro, 2026-11-02, spec review]. Correction: the spec session first wrote "batch 1 only, no batch sweep", which contradicted Ciro's earlier decision to keep the LLaDA and Dream batch sweeps (`04-benchmarks.md` §7); the one-shot spec followed that version. Reason: Dream vs Qwen2.5-7B is the only full-canvas pair that shares its AR's tokenizer, so it helps separate full diffusion from a tokenizer change, which go together in LLaDA vs Llama-3 [hypothesis: design argument].
- **Q2.4 [decided: Ciro, 2026-11-01, extended on his request].** On the L4, from which batch size does the AR produce more output words per second than the dLLM, in Spanish and in English? Two dLLM families, plus Dream vs Qwen2.5-7B as a second full-canvas sweep (`04` §7; correction 2026-11-02, see Q2.3):
  - **Block diffusion:** Fast-dLLM v2 7B at threshold 0.9, with the sub-block cache on and off, vs Qwen2.5-7B-Instruct.
  - **Full canvas:** LLaDA-8B-Instruct at its operating point vs Llama-3-8B-Instruct. Ciro asked for a full-canvas dLLM as a base. LLaDA is [agent's call]: it is the most-cited dLLM in our papers folder (73 of 84 PDFs mention it case-insensitively, 69 with exact case) [Erratum 2026-11-02, spec review R3: first written as 64 of 84, which is the exact-case count for "Dream"].
  - **Batch range:** from 1 until out-of-memory, with at least 3 timing repeats.
  - **Batching protocol** [decided: Ciro, 2026-11-02, with Q2.5]: static batches, output forced to the same fixed length for AR and dLLM (as Peng et al. 2510.18480 §4.2.2), one prompt-length bucket per batch. The out-of-memory batch is itself a result. On 24 GB, LLaDA is expected to run out of memory at about batch 4. [hypothesis: arithmetic, not measured] Going beyond that needs an 80 GB GPU.
  - **Literature:**
    - Peng et al. (2510.18480): the dLLM wins only up to batch 2–4.
    - Fast-dLLM v2 (2509.26328): the dLLM is ahead up to batch 64.
    - Kim et al. (2510.04146): LLaDA throughput stops growing with batch.
- **Q2.8 [agent's call: conditional on the Nemotron GPU gate, `03-models.md`] (same-weights paradigm contrast).** If Nemotron-Labs-Diffusion-8B passes its GPU smoke test: on the E2 benchmarks, is the score difference diffusion mode − AR mode (same weights) more negative in Spanish than in English, and how do speed and cost compare? Diffusion mode runs at τ = 0.9, block 32; AR mode is greedy with KV cache.
  - Same contrast form and decision rule as Q2.1.
  - It is the only contrast that isolates the decoding paradigm from training differences.
  - If the gate fails, Q2.8 is dropped and recorded in the deviation log.
- **Q2.9 [decided: Ciro, 2026-11-02] (short vs long prompt; details in `04-benchmarks.md` §7).** On MGSM at batch 1, does the per-problem wall-clock ratio LLaDA-8B-Instruct / Llama-3-8B-Instruct grow more from 0-shot to 8-shot native CoT in Spanish than in English? LLaDA runs at its primary point, 2 tokens per step (consistency fix 2026-11-02: `04` §7 first said 1 token per step, before E2 dropped those runs).
  - **Secondary:**
    - the same interaction for Dream vs Qwen2.5-7B and Fast-dLLM v2 vs Qwen2.5-7B;
    - MGSM accuracy, 8-shot vs 0-shot, per language.
  - **Why:** no paper in our folder crosses prompt length with language. Kim et al. and Peng et al. vary prompt length in English only and report no quality at the long prompt.
- **Q2.5 [decided: Ciro, 2026-11-02: the agent's recommendation below — no measured experiment; static batches with forced output length as the Q2.4 protocol; cheap estimate from batch-1 traces only] (descriptive).**
  - **Subagent findings, 2026-11-02 (not human-reviewed):**
    - **Peng et al.** run batches in HF Transformers with output forced to a fixed length, past EOS (§4.2.2) [sourced].
    - **Kim et al.** use a fixed number of steps per block [sourced]. So in both, waiting for a slower sequence cannot happen by construction, except in Peng's threshold ("+parallel") runs, where it is not discussed.
    - **Fast-dLLM v2's own `generate()`:**
      - advances a batch in lockstep per sub-block (`modeling.py` L758);
      - stops the whole batch when any sequence emits EOS (L707);
      - takes no attention mask (L653) [sourced: remote code, 1.5B snapshot 25093b6f and HF main].
    - **A dLLM equivalent of continuous batching exists only as research prototypes.** BlockServe 2607.08930 (block-level eviction and refill, LLaDA/Dream, no code link) is one example. None supports Fast-dLLM v2 in HF [sourced].
    - **HF `generate` is static batching.** HF has a separate continuous-batching API (`generate_batch`) [sourced: HF docs].
  - **Agent's recommendation:**
    - Drop it as a measured experiment.
    - Replace it with a protocol choice for Q2.4: static batching with output forced to a fixed length for both AR and dLLM, as Peng does. `scripts/speed_ar.py --fixed-length` already does this for AR. Use one prompt-length bucket per batch.
    - With threshold, the dLLM still waits within each sub-block. That cost is real and is included in its throughput.
    - Keep only a cheap estimate from batch-1 traces (no GPU): forward passes wasted per sub-block for the dLLM, and longest minus mean output length for the AR, es vs en.
    - An AR curve with HF continuous batching could be added, labelled as an engine ceiling, not as the paradigm comparison. When several requests share a batch, each needs a different number of steps, and the batch keeps running until its slowest request finishes. How many forward passes does that waste, for the dLLM with a threshold count rule and for the AR (which waits for its longest output), in Spanish and in English?
  - **First estimate:** from batch-1 runs, no extra GPU time. **Then:** measured.
  - **Why:** it explains the Q2.4 result, and it is the batching hypothesis of issue #12.
- **Q2.6 [decided: Ciro, 2026-11-02: measure it] (validity check before any speed claim).** In our dLLM loop and in the AR path, what share of the measured time is GPU computation, and how much is Python/CPU overhead?
  - **How:** PyTorch profiler, summing kernel time from the trace, as the source paper does.
  - **Why:** "Serving Masked Diffusion LLMs: Characterization and Design Principles from Real Hardware" (arXiv 2608.23807, §IV-C/D) reports that only 24.4% of the wall clock is GPU kernel time for LLaDA-8B + D2F on an H200 at batch 1. If our loop is like that, our speed numbers measure our code, not the model or the planner.
  - **Rule:** speed results are labelled "overhead-bound" if the GPU share is below a bar fixed in advance (decision point 2).
- **Q2.7 [decided: Ciro, 2026-11-02: the agent's recommendation below] (scope decision).** Which AR baseline do we compare against: HF `generate`, our loop, an optimized engine (vLLM, SGLang), or speculative decoding?
  - **What differs between the two AR paths:**
    - Both run the same model with the same `DynamicCache`: a prefill, then one forward pass per token (`src/dllm_planners/models/ar.py`).
    - The difference is the code around each forward pass. HF `generate` is the library's generic decoding loop.
    - Our loop (`src/dllm_planners/decoding/loop.py`) is built for observing planners: per step it calls the planner, counts NFE and, in trace mode, records per-step data and synchronizes the GPU after every forward.
    - So comparing the AR in both paths measures our loop's overhead.
  - **Agent's recommendation, primary:** AR with Hugging Face `generate` and KV cache (SDPA attention, bf16), on the same L4, with the same prompts and token cap as the dLLMs.
    - Peng et al. ran both AR and dLLMs on HF transformers with SDPA. [sourced: 2510.18480 §4.2, via subagent]
    - The LLaDA paper compares against LLaMA3 with and without KV cache. [sourced: 2502.09992 App. B.7, via subagent]
    - So our numbers sit next to the literature's, and `scripts/speed_ar.py` already implements it.
  - **Agent's recommendation, check:** the AR also through our own decode loop in timing mode, the same code path as the dLLMs. This shows the gap is not an artefact of HF's engine versus our loop. Q2.6 reports the GPU-time share of both paths.
  - **Agent's recommendation, out of scope with a reason (issue #12 allows this):**
    - **Optimized engines (vLLM, SGLang):** our dLLMs run in a research loop with no engine of comparable maturity. Optimized AR against a research-loop dLLM would mostly measure engineering. For scale, dInfer reports about 10× over Fast-dLLM from algorithmic changes (new decoding methods) and system changes together, on LLaDA-MoE with 8×H800 [sourced: 2510.08666 abstract, §4.2, read by spec review R3]. [Erratum 2026-11-02: this first said "from systems work alone". The decision stands, with this reason restated: Ciro, 2026-11-02, spec review.]
    - **Speculative decoding:** it is a project in itself.
    - **Stated limitation:** Uno (2609.04010) says that "practical acceleration should be evaluated at realistic batch sizes", and it uses speculative AR baselines (EAGLE-3, DFlash) [sourced: intro, read by spec review R3]. Our results speak only to same-engine comparisons. [Erratum 2026-11-02: this first said that Uno argues a practical dLLM "has to beat a speculative AR", a paraphrase not in the paper.]

### E3a. Amount of parallelism and published planners, es vs en

**E3a-1. Fixed tokens per step** (top-k with k ∈ {1, 2, 4, 8}). Block length and token cap are fixed.

k = 1 stays in the sweep [decided: Ciro, 2026-11-02; reconfirmed in the spec session after weighing keep / drop / subsample]. It is the costliest point: for LLaDA and Dream, which always run every step, about 53% of the {1, 2, 4, 8} sweep's forward passes per model and benchmark (1 / (1 + ½ + ¼ + ⅛)) [hypothesis: cost proportional to forward passes]. **Budget cut option, not decided:** keep k = 1 only on a fixed subsample, e.g. 100 items per language, at the price of a larger smallest detectable effect for Q3a.1 and Q3a.2. For LLaDA and Dream it is also the authors' own quality setting:
- **Why it is there:** it is the only point with no co-revealed pieces in the same model, so it separates the broken words the model makes anyway from those that parallel decoding adds (Q3a.2, H-001).
- **If it is dropped:** Q3a.1 and Q3a.2 become slopes from k = 2 to k = 8.

- **Q3a.1 [decided: Ciro, 2026-11-01].** When the dLLM reveals k = 2, 4 or 8 tokens per step, does its score drop more in Spanish than in English, each language measured against its own k = 1 point (the E3a reference cell)?
  - **Per model;** MGSM, FLORES, plus IFEval for block-diffusion models only (IFEval is not run on LLaDA or Dream; `04-benchmarks.md` decision A).
  - **Also checked:** whether the answer changes when parallelism is matched per word instead of per token.
- **Q3a.2 [decided: Ciro, 2026-11-01].** Does the broken-word rate per 100 words rise more with k in Spanish than in English?
  - This is H-001 on standard benchmarks with an English control.
- **Q3a.3 [decided: Ciro, 2026-11-01] (gate for E3b).** At the E3b setting (k = 4; for threshold models also at τ = 0.9), what percentage of generated Spanish words made of several tokens had pieces revealed in the same forward pass?
  - If it is below a threshold fixed in advance, E3b does not run for that model.

**E3a-2. Published planners at matched cost.** Each applicable planner runs at 2–3 budget points per model. Curves show quality against forward passes per word, and against seconds per item once timing exists.

- **Q3a.4 [decided: Ciro, 2026-11-01].** In Spanish, which published planner gives the highest score at each level of forward passes per word?
- **Q3a.5 [decided: Ciro, 2026-11-01].** If the planner is chosen by its English results, how much Spanish score is lost compared with choosing it by its Spanish results?
  - A loss within the margin means published English rankings carry over to Spanish.

### E3b. What gets committed together

Top-k with k = 4. Arms are matched on the number of positions per step; if fewer are eligible, the shortfall is reported. Results are stratified by model family (block vs full canvas).

- **Q3b.1 [decided: Ciro, 2026-11-01].** In Spanish with k = 4, does `one-per-word` (never reveal two pieces of the same word in one step) leave fewer broken words per 100 words than `co-reveal`, without lowering the guard scores beyond the margin? The guard is MGSM and IFEval for block-diffusion models, and MGSM and FLORES for LLaDA and Dream (IFEval is not run on them).
- **Q3b.2 [decided: Ciro, 2026-11-01].** Is that reduction larger than the reductions from two controls at the same k?
  - **The controls:** a rule that only forbids revealing two neighbouring positions together, and `one-per-word` applied to fake word boundaries.
  - **Yes:** word identity matters beyond adjacency. That would be new.
  - **No:** the effect is explained by adjacency alone. DUS (2506.19037, Table 11, LLaDA-8B-Base) reports that self-confidence planners leave 49–58% of co-decoded tokens adjacent. SetCommit (2610.31120, Fig. 3) reports a gain for a dispersed rule in a branch experiment. Neither measures broken words, so the link to broken words is our hypothesis. [Erratum 2026-11-02, spec review R3: this first called it "the known adjacency effect".]
- **Q3b.3 [decided: Ciro, 2026-11-01] (tier 2).** Is the `one-per-word` reduction larger in Spanish than in English?
- **Q3b.4 (backlog).** Is preventing broken words (word-level grouping) as good as repairing them (remasking methods such as CoDR)? This needs revocable commits, a change to the shared planner interface.

## 5. Planners in scope

[decided: Ciro, 2026-11-01, together with E3a and E3b]

Applicability per model (copied here from `../drafts/questions-v3.md` §6, so this file is self-contained; Nemotron behaves like Fast-dLLM v2 as a block model, [agent's call]):

| Planner | Changes | Fast-dLLM v2 / Nemotron (block) | LLaDA (pure diffusion) | Dream (full canvas) | Tier | In harness |
|---|---|---|---|---|---|---|
| Model default | — | threshold 0.9 | low-confidence top-k schedule | entropy top-k schedule | 1 | yes |
| top-k, k ∈ {1,2,4,8} | count | yes | yes | yes | 1 | yes (bench `topk` rate missing for block models) |
| top-k, random order | order | yes | yes | yes | 2 | no |
| Fast-dLLM threshold τ | count | yes | not under pure diffusion (it collapses; `03` §4) | needs a confidence order | 1 | yes |
| Fast-dLLM factor | count | yes | yes | yes | 1 | no |
| EB-Sampler | count | yes | yes | yes | 1 | no |
| PARD (leftmost accepted prefix under a confidence, margin or entropy threshold, 2607.24306 §3; erratum 2026-11-02, first written as "static leftmost-k") | grouping (contiguous prefix; mapping unverified) | yes | no | no | 1 in E3a-2, 2 in E3b | no |
| DUS | count + anti-adjacency | unknown with sub-block 8 | yes | yes | 1 in E3a-2, 2 in E3b | no |
| `one-per-word`, `word-serial`, `word-gated`, `random-paced` | grouping | yes | yes | yes | 1 / 2 | no |
| no-adjacent-pair, shifted-boundary placebo | grouping control | yes | yes | yes | 1 | no |
| SetCommit (selection only) | grouping (soft anti-adjacency) | unknown | yes | yes | 2 | no |
| LSP | prefix cut at delimiters | unknown | yes | yes | 3 | no |
| Learn2PD | learned count | no | public checkpoint | no | 3 | no |
| CoDR, ReMDM | remasking | conflicts with prefix cache | yes | yes | backlog | no |

Excluded:
- needing training: dSpark, D2F, UPO, dUltra, TIPS, ADJUST, CoDD; the Jazbec et al. policy only if checkpoints exist;
- extra forward passes: RPS, LookUM, DARD, APD;
- model-specific: OBA, PACE;
- theory only;
- early exit, a separate "when to stop" axis: Prophet, C⁴.

New grouping rules that are not ADR-0001 names (no-adjacent-pair, shifted-boundary placebo) need names agreed with Ciro. Published planners keep their published names.

| Group | Planners |
|---|---|
| E3a, already in the harness | Each model's default; top-k k ∈ {1, 2, 4, 8}; Fast-dLLM threshold |
| E3a, to add | Fast-dLLM factor; EB-Sampler; PARD (block models only); DUS |
| E3b, tier 1 | `co-reveal`; `one-per-word`; `random-paced`; no-adjacent-pair; shifted-boundary placebo |
| E3b, tier 2 | `word-serial`; `word-gated`; DUS; SetCommit (selection only); PARD |
| Tier 3 | LSP; Learn2PD public checkpoint (LLaDA only) |
| Backlog | CoDR, ReMDM (remasking) |
| Excluded | Planners that need training; that use extra forward passes; that are model-specific; or that are theory only |

## 6. Carried into the next decision points

These are proposals in `../drafts/questions-v3.md` §1 and §7–9. None of them is decided.

- **Point 2, metrics:**
  - margins: 5 pp accuracy, 2 chrF++, 1 broken word per 100 words, 10% on time ratios;
  - gates: the E3 floor, E3b exposure at 10%, the GPU-time share at 70%;
  - broken-word validation in es and en (human labels needed);
  - word definition; MGSM lenient scoring; language fidelity.
- **Point 3, models:**
  - operating point per model;
  - Dream greedy vs the authors' sampled recipe;
  - LLaDA and Dream block length;
  - SDAR or Nemotron (Nemotron would add a same-weights AR vs diffusion question);
  - the shortfall rule.
- **Point 4, benchmarks:** token cap per model × benchmark, identical in both languages; FLORES subsample size; the pilot split.
- **Point 5, plots and tables:** reviewers' minimal sets in `../drafts/review-e0-e2-v1.md` and `../drafts/review-e3-v1.md`.
- **Cost:** the first estimate was about 550 L4-hours against about 260–280 available [hypothesis]. That estimate (drafts v3 §7) is stale: it assumed FLORES subsampled to 300 sentences and IFEval on LLaDA, both since reversed. A pilot measures real times; then the grid is cut by this priority order [agent's call]:
  1. E0 and the pilot.
  2. E2 quality: Q2.1, Q2.2.
  3. E3a-1 and the Q3a.3 exposure gate.
  4. E3b tier-1 arms where the gates pass.
  5. E3a-2 on Fast-dLLM v2, then LLaDA.
  6. E2 timing (Q2.3, Q2.4, Q2.6, Q2.9) once timing mode and batching exist.
  7. Tier 2.
- **Results that make later runs unnecessary** [agent's call]:
  - Q2.1 gate fails → the model leaves E3 for that benchmark.
  - Q3a.3 exposure below the threshold → no E3b for that model.
  - Q3a.1 and Q3a.2 both "No" → E3b loses its Spanish motivation.
  - Q2.6 fails → no speed claims until the loop is optimized.
  - The Nemotron gate fails → Q2.8 is dropped.
- **H-001:** whether it moves to the standard benchmarks, with `datasets/es-handwritten-v1.jsonl` becoming exploratory.
