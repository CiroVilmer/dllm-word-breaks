# Methods fact sheet (ACL paper: Experimental Setup and appendix)

Scope: read-only extraction at commit b445842 (worktree `docs-paper-acl`). Every bullet ends with its source in backticks (`path:line` or `path §section`). Paths are relative to the worktree root unless shown as absolute. Where the repo does not state something, the bullet says NOT STATED. Where sources disagree, the item is marked CONTRADICTION and the conflict is listed in the last section.

Caveats for the author:
- Facts were extracted by read-only agents and spot-checked by the lead only where noted. Items marked "(derived)" are inferences from code, not statements in the repo.
- Nothing here is a result. Numbers quoted from RESULT files are the authors' measurements, not reviewed by a human (the RESULT files say so).
- Gitignored outputs (`runs/`, `results/*/items.csv`) were not read.

---

## 1. Models

- **fast-dllm-v2-7b:** HF id `Efficient-Large-Model/Fast_dLLM_v2_7B`; revision `0661abf5f9f0ee338970d091052a26c8efa51974`; mask id 151665; block-diffusion; `trust_remote_code: true` (`configs/models.yaml:14-22`).
  - Dtype: `default_dtype: auto` in the registry, resolved by code to bf16 if compute capability ≥ 8, else fp16 (`src/dllm_planners/runs/config.py:32-33, 65, 297-301`). On the L4 the run dtype is bf16 (`results/comparison-final/checkpoint-0/RESULT.md:3`).
  - Loader: `from_pretrained(hf_id, dtype, revision, trust_remote_code)`; tokenizer from the same hf_id and revision (`src/dllm_planners/models/fast_dllm_v2.py:267-274`). Batched engine uses the same loader (`src/dllm_planners/models/fast_dllm_v2_batch.py:185`).
  - Registry comment says the 7B tokenizer is byte-identical to the 1.5B: `configs/models.yaml:14`. NOT STATED as verified.
- **qwen2.5-7b-instruct-ar (AR baseline):** HF id `Qwen/Qwen2.5-7B-Instruct`; revision `a09a35458c702b33eeacc393d103063234e8bc28`; AutoModelForCausalLM; `trust_remote_code: false`; `default_dtype: auto`; stop id 151645 with the Fast-dLLM v2 pair (`configs/models.yaml:82-93`). Loaded with the registry hf_id, revision and resolved dtype (`src/dllm_planners/models/ar.py:249-260`).
  - AR cells use `engine: hf-generate` (`configs/experiments/cp3-ar-mgsm.yaml:15`).
- **nemotron-labs-diffusion-3b (diffusion mode):** HF id `nvidia/Nemotron-Labs-Diffusion-3B`; revision `0d51902da1f8869f83413ce642fab402fa5641e0`; mask id 100; AutoModel; `trust_remote_code: true`; `default_dtype: bfloat16` (`configs/models.yaml:111-118`).
  - Tokenizer: `AutoTokenizer.from_pretrained(hf_id, revision, trust_remote_code)`. Model: `from_pretrained(hf_id, dtype=dtype)` (`src/dllm_planners/models/nemotron.py:46-65`).
  - Diffusion mode is set by `diffusion_mode(model, on=True)`, which sets `self_attn.diffusion_lm` on each encoder layer (`src/dllm_planners/models/nemotron.py:69-90`).
  - Size: the registry and all Nemotron configs use the 3B. The specs say 8B (see CONTRADICTIONS, item C1).
- **nemotron-labs-diffusion-3b-ar (AR mode, same weights):** same hf_id and revision; `same_weights_as: nemotron-labs-diffusion-3b`; `default_dtype: bfloat16` (`configs/models.yaml:120-130`).
  - AR mode: every forward runs inside `diffusion_mode(model, on=False)`, which sets `diffusion_lm = False` on each layer. The remote code's `ar_generate` is not called; the harness runs its own loop (`src/dllm_planners/models/nemotron_ar.py:1-13, 66-80`).
  - Batched AR loader: `load_nemotron_ar_batch` (`src/dllm_planners/runs/profiles.py:558`).
- **llada-8b-instruct:** HF id `GSAI-ML/LLaDA-8B-Instruct`; revision `08b83a6feb34df1a6011b80c3c00c7563e963b07`; mask id 126336; AutoModel; `trust_remote_code: true`; `default_dtype: auto` (`configs/models.yaml:34-42`).
  - Loader: `from_pretrained(hf_id, dtype=dtype)`; tokenizer `AutoTokenizer.from_pretrained(hf_id, revision)` (`src/dllm_planners/models/llada.py:57-62`).
- **Dtype rule for all models:** the registry `default_dtype` field is not read by any code. The effective dtype is always `cfg.dtype`, default `"auto"` (`src/dllm_planners/runs/config.py:65, 297-301`; `src/dllm_planners/models/fast_dllm_v2.py:258` is the only mention, in a docstring).
- **GPU:** one NVIDIA L4, 22.0 GiB visible, bf16, on a GCP VM (`results/comparison-final/checkpoint-0/RESULT.md:3`; `results/comparison-final/checkpoint-1/RESULT.md:3`). GPU count: NOT STATED.

## 2. Decoding loop

- **One step:** one `_run_window` iteration is one decode forward: forward, planner select, reveal, record (`src/dllm_planners/decoding/loop.py:213-242`). Prefill runs once before the blocks (`loop.py:277`). A commit forward runs after each block unless the block is already settled (`loop.py:285-288`). A skipped commit is not counted (`loop.py:286-287`).
- **Candidate positions:** the masked positions inside the current window (`loop.py:214`).
  - Fast-dLLM v2: window = 8-token sub-block inside a 32-token block (`src/dllm_planners/decoding/windows.py:11-48`; `src/dllm_planners/runs/profiles.py:34-35, 384`). The model is fed the whole 32-token block for every sub-window (`windows.py:14-17`; `fast_dllm_v2.py:184-186`).
  - LLaDA: one window over the whole canvas, because block size equals the cap (`windows.py:91-107`; `profiles.py:582`; `configs/experiments/cp1-llada-mgsm.yaml:9-15`).
  - Nemotron: one window per 32-token block, aligned to the prompt end (`windows.py:51-88`; `profiles.py:508`).
- **Block size:** 32 for Fast-dLLM v2 and Nemotron (`windows.py:11-88`; `specs/comparison_experiment/spec-final/spec.md:47`). LLaDA: block = generation length = cap (`configs/experiments/cp1-llada-mgsm.yaml:11, 15`).
- **Sub-block size:** 8 for Fast-dLLM v2 (`profiles.py:34-35`; `profiles.py:36-38`, `BATCHED_LOADER_KWARGS = {block_cache: True, small_block: 8}`). A sub-block restricts candidates to its 8 masked positions (`windows.py:38-47`).
- **KV cache:**
  - Loop engine (B = 1): prefill caches the block-aligned prompt prefix (`fast_dllm_v2.py:161-178`). Decode forwards do not update the cache (`fast_dllm_v2.py:181-190`). The commit forward appends the block (`fast_dllm_v2.py:226-245`). The loop has no sub-block cache (`fast_dllm_v2.py:1`).
  - Batched engine: sub-block cache on by default (`fast_dllm_v2_batch.py:122-123, 136-147`). "Sub-block cache off" = `block_cache=False`: each sub-window forward runs over the full block (`fast_dllm_v2_batch.py:118-132`).
  - LLaDA: no KV cache (`src/dllm_planners/models/llada.py:10`).
- **Greedy vs sampling:** greedy. The token is the argmax (`fast_dllm_v2.py:194-196`). The seed is used only by the random-paced planner (`src/dllm_planners/bench/spec.py:26-27`). LLaDA: temperature 0 (`specs/comparison_experiment/spec-final/spec.md:52`). Dream is sampled (out of scope here).
- **Stop rule:** `StopPolicy.settled` is true when a stop id is revealed and nothing before it in the region is masked (`src/dllm_planners/decoding/stop.py:32-42`). Checked at block head (`loop.py:280-281`) and before each window (`loop.py:215`). Output is cut after the first stop id (`stop.py:44-49`; `loop.py:290`). Full-diffusion models have no early exit (`stop.py:12-14`).
  - Fast-dLLM v2 stop id 151645 (`fast_dllm_v2.py:41-42`). LLaDA stops on 126348 or 126081 and suppresses EOS confidence unless `no_eos_suppress` (`llada.py:28-32`; `profiles.py:152-159`).
  - Spec: output cut at the first end-of-text token before scoring, same for dLLM and AR (`specs/comparison_experiment/spec-final/spec.md:82`).
- **Max new tokens per benchmark** (run configs cp1 to cp4 and nemo):
  - MGSM 512 (`configs/experiments/cp1-main-mgsm.yaml:10`; `cp4-dllm-mgsm.yaml:19`; `nemo-a-mgsm.yaml:23`).
  - FLORES+ 128 (`cp1-main-flores.yaml:10`; `cp1-llada-flores.yaml:11`).
  - IFEval 1280 (`cp1-main-ifeval.yaml:10`; `cp4-dllm-ifeval.yaml:16`).
  - Spec: MMLU-ProX 512; IFEval 1280 "proposed" (`spec.md:75-77`).
  - Which config is the final one: NOT STATED.
- **Batch size per model** (as set in configs):
  - Fast-dLLM v2 7B: 16 in every cp1 to cp4 cell (`cp1-main-mgsm.yaml:14-18`; `cp2-arms-mgsm.yaml:16-27`; `cp3-dllm-mgsm.yaml:22-33`).
  - Qwen2.5-7B AR: 16 (`cp3-ar-mgsm.yaml:15`).
  - LLaDA: no batch key; header says batch 1 (`cp1-llada-mgsm.yaml:2`).
  - Nemotron: 32, padded (`nemo-a-mgsm.yaml:25-32`; `nemo-b-mgsm11.yaml:27-29`).
  - CONTRADICTION (C2): spec §2.4 says "All quality runs ... decode at batch 1" (`specs/comparison_experiment/spec-final/spec.md:93`), but the cp0 and cp1 configs run Fast-dLLM v2 at batch 16 (see above).
- **"Finished rows keep":** default is `keep`. A settled row becomes inert and is never removed (`src/dllm_planners/decoding/batch_loop.py:29-30, 61-65, 312`). `drop` removes finished rows at the end of each block (`batch_loop.py:694-716`). Bench cells use `keep` (`profiles.py:39`; `src/dllm_planners/bench/execute.py:885-900`). Keep vs drop is a sensitivity diagnostic (`results/comparison-final/checkpoint-0/RESULT.md:68-73`).
- **Hardware:** NVIDIA L4 24 GB class (see §1).
- **NFE counting:** counters live only in the loop: prefill (`loop.py:125`), each decode forward (`loop.py:217-218`), each commit (`loop.py:145`). `nfe_total` is the sum over roles; `nfe_decode` is the decode role (`src/dllm_planners/decoding/types.py:61-77`). Spec: "forward passes counted in the decode loop, total and by role" (`spec.md:153`). The AR HF path does not record NFE (`results-schema.md`, §6 rule, quoted in `specs/comparison_experiment/spec-final/deviation-log.md:43`).
- **Tokens per forward (TPF), as defined:**
  - Spec: "*Content:* tokens before the first stop / forwards up to the forward that committed the last of them. *Raw:* all committed tokens / all forwards" (`specs/comparison_experiment/spec-final/spec.md:154`).
  - Schema: `tpf_content` = `out_tokens_content` / `nfe_to_last_content`; `tpf_raw` = `out_tokens_raw` / `nfe_total` (`specs/comparison_experiment/spec-final/results-schema.md:178-179, 216-218, 288`). Code: `src/dllm_planners/analysis/items.py:44-50`.
  - Three variants exist in code: see CONTRADICTION C4.
- **Forwards per output word:** spec: NFE / output words (`spec.md:155`; schema `results-schema.md:219, 287`). Code uses (decode + commit) / output words, with prefill reported separately (`src/dllm_planners/analysis/items.py:51-63, 414-421`). See C3.

## 3. Decoders and planners (as implemented)

- **(a) top-k, k = 1, 2, 4, 8:** `TopK` takes the k highest-scoring units, stable descending sort, ties to the lowest index (`src/dllm_planners/decoding/planners/count.py:20-63`). Candidates are the masked positions of the current window, i.e. the current 8-token sub-block for Fast-dLLM (`loop.py:214`; `windows.py:38-47`). Not the whole 32-token block. The plan rejects k larger than the window of 8 (`src/dllm_planners/bench/spec.py:12-15`).
- **(b) threshold, τ = 0.9:** `Threshold` reveals every candidate with score strictly above τ, then always adds the argmax (`count.py:235-259`; argmax ties to the first maximal index, `count.py:254`). If none passes, exactly one candidate (the argmax) is revealed (`count.py:258`). The code's label for this case is `forced_min`, which is a misnomer for a maximum (`count.py:258`).
- **(c) threshold-prefix, and L2R:** `ThresholdPrefix` scans candidates in ascending position, takes the leading run with conf > τ, and if that run is empty reveals the leftmost candidate, label `forced_leftmost` (`count.py:265-308`). Candidates are the masked positions of the sub-block (`count.py:274-276`); the code marks the sub-block scope as a hypothesis (`count.py:276-277`).
  - PARD in the experiments = threshold-prefix with τ = 0.9 (`results/comparison-final/checkpoint-3/RESULT.md:9-14`; `checkpoint-4/RESULT.md:16-17`).
  - L2R = threshold-prefix with τ = 1.0 (`configs/experiments/cp4-dllm-mgsm.yaml:5-7`; `configs/experiments/nemo-a-mgsm.yaml:30`).
  - Derived from code (not measured): conf is a softmax probability ≤ 1, so conf > 1.0 is never true. The run is empty, and the leftmost masked candidate of the sub-block is revealed (`count.py:302-307`). So each decode forward reveals exactly one token, at the leftmost masked position of the current sub-block. A commit forward also appends one forced token (`fast_dllm_v2.py:239-244`; `types.py:117-118`). The leftmost-of-the-block reading is therefore not what the code does; it is the leftmost of the sub-block.
  - No separate L2R code path exists (grep for "l2r" and "left-to-right" finds only comments and docstrings: `count.py:267, 284`).
- **(d) confidence:** `conf` = softmax probability of the argmax token, computed in model dtype unless `softmax_dtype` is set (`fast_dllm_v2.py:142-148, 194-196, 216`); batched path in `batch_loop.py:176-192`. The ordering score for grouping is `conf` (`grouping.py:28, 62`), not entropy.
- **(e) LLaDA `steps32 / steps128 / steps512`:**
  - Meaning: N = steps = max_new_tokens / v, where v is the `steps_fraction` value (`spec.py:7-8, 627-629`). For MGSM (cap 512), k = 1 gives steps512 and k = 4 gives steps128. For FLORES+ (cap 128), k = 1 gives steps128 and k = 4 gives steps32 (`configs/experiments/cp1-llada-flores.yaml:11-16`).
  - These literal strings appear in no config (grep of `configs/` is empty); they are generated slugs (`spec.py:629`).
  - gen_length = max_new_tokens (`cp1-llada-mgsm.yaml:11`); block_length = block size = cap (`cp1-llada-mgsm.yaml:15`). The literal keys `gen_length` and `block_length` are not in the code; NOT STATED as keys.
  - Remasking: none. `DecodeState.reveal` only writes into masked positions and refuses others (`types.py:105-123`). Selection is top-k by confidence over the masked positions (`count.py:149-163`). "Low-confidence" in the config header refers to the ordering (`cp1-llada-mgsm.yaml:2`; `llada.py:6-7`).
  - Schedule: `ScheduledTopK` uses `linear_transfer_schedule(width, steps_per_block)` with `steps_per_block = ceil(steps / num_blocks)` (`count.py:84-121`; `schedules.py:10-47`). Per-step counts are not constant k: each count is round(remaining / (steps − j)) (`schedules.py:25-27`, derived). Zero counts are dropped, so forwards can be fewer than steps (`schedules.py:14-15, 43-44`). So "steps = cap / k" is nominal.
  - Spec states LLaDA as "fixed tokens per step, low-confidence order ... steps = cap / k" (`specs/comparison_experiment/spec-final/spec.md:52`).

## 4. Grouping rules (k = 2 arms), R3, and checkpoint mapping

- **(a) co-reveal (plain top-k):** one unit per candidate, scored by `score` if set, else `conf`. Forbids nothing (`src/dllm_planners/decoding/planners/grouping.py:52-63`).
- **(b) one-per-word:** conflicts are all pairs of candidates with the same word id ≥ 0. Candidates are taken in score order, "skipping a candidate whose word already has a piece chosen this step, until k or none left" (`grouping.py:66-85`, quote at `:67-69`). Candidates with word −1 (punctuation, digits, newlines) never block (`grouping.py:73`; `src/dllm_planners/tokenization/predicted_words.py:10`). Masked-position words come from R3 via `StepView.word` (`src/dllm_planners/models/fast_dllm_v2.py:12-14, 45-56`).
- **(c) no-adjacent-pair:** a conflict is a pair of consecutive candidates (in the `pos` list) whose positions differ by 1. Revealed tokens do not count (`grouping.py:88-103`). The code cites "Ciro, 2026-11-08".
- **(d) random-paced (pacing control):** let c_t be the number of positions that top-k × one-per-word reveals from the same view; let co be the positions top-k × co-reveal reveals. Draw c_t of co uniformly with `torch.randperm` on a generator seeded by `blake2b(f"{seed}:{nfe_decode}")` (`grouping.py:156-222`). It matches the per-step token count and the co-reveal candidate pool, not the forward count; `nfe_decode` only seeds the draw.
- **(e) shifted-boundary (placebo):** fake word starts = the window's R3 word starts plus `shift = 1` (`grouping.py:125-136`). Fake starts after the last candidate are dropped and counted in `placebo_dropped` (`grouping.py:116-117, 137, 149`). Each word-bearing candidate joins the nearest fake start at or before it. Candidates before the first fake start share a left-context group (`_LEFT_CONTEXT = -2`). Candidates with word −1 stay out. One-per-word then runs on these fake ids (`grouping.py:106-153`). `StepView.window_word_starts` was not read.
- **(f) Code vs planned definitions:** planned in `specs/comparison_experiment/spec-final/spec.md` §6.0 (lines 494-497).
  - one-per-word, random-paced and no-adjacent-pair match the spec text.
  - shifted-boundary differs: the spec says "shifting every word-start position of the predicted segmentation" (`spec.md:497`); the code uses only window word starts, drops starts past the window, and adds a left-context group. Its docstring cites ADR-0014 (proposed) (`grouping.py:107-109`).
  - random-paced paces on one-per-word, not word-serial as in ADR-0001; the spec states this divergence (`spec.md:495`; `spec-final/open-decisions.md:128`, OD-31).
  - Names of the two controls are not agreed (`open-decisions.md:127`, OD-30).
- **(g) R3 (masked-word rule):** a masked position joins its left neighbour's word iff all four hold: its raw piece does not start with "Ġ"; the left neighbour's decoded text does not end with a newline; its first non-space character is a letter; the left neighbour ends with a letter. The walk stops at position 0 or at a `mask_id` (`src/dllm_planners/tokenization/predicted_words.py:1-20`). The spec said R3 was still open (`spec.md:499`, OD-51); the code implements it.
- **(h) R3 agreement, checkpoint 0** (`results/comparison-final/checkpoint-0/tables/word_rule_agreement.json:3-64`; `checkpoint-0/RESULT.md:194-200`). Fast-dLLM v2 7B, 9 pilot cells (3 benchmarks × {k1, k4, τ 0.9}), B = 16, 450 samples per language. Measured:

  | Lang | Token agreement | Pair agreement | Wrong join rate | Wrong split rate | Steps with changed conflict set |
  |---|---|---|---|---|---|
  | es | 0.867 | 0.951 | 0.0235 (20,449 / 869,082 pairs) | 0.0250 | 0.265 |
  | en | 0.927 | 0.991 | 0.0043 (3,204 / 744,604 pairs) | 0.0047 | 0.053 |

  Reported as "Not reviewed by a human" (`checkpoint-0/RESULT.md:248-250`).
- **(i) What each checkpoint ran** (`results/comparison-final/checkpoint-N/RESULT.md` headers):
  - cp0: Fast-dLLM v2 7B, B = 16. top-k k = 1, k = 4 and τ 0.9 on MGSM, FLORES+ and IFEval pilots (50 pairs each); plus a batch-1 check and the R3 table. No E3b arms (`checkpoint-0/RESULT.md:3, 172-196`; `configs/experiments/cp0-pilot-mgsm.yaml:6`).
  - cp1: Table 37 (Fast-dLLM v2, B = 16, τ 1.5); LLaDA at batch 1 (LL-k cells). Its k = 2 co-reveal cell is reused by cp2 (`checkpoint-1/RESULT.md:1-3`; `checkpoint-2/RESULT.md:13`).
  - cp2: Fast-dLLM v2, top-k k = 2 × four arms: one-per-word, random-paced, no-adjacent-pair, shifted-boundary (suffixes gopw, grp, gnap, gsb; the suffix-to-arm mapping is the agent's inference from the header). MGSM 200 pairs, IFEval 491 pairs. Co-reveal k = 2 was not rerun (`checkpoint-2/RESULT.md:1, 9-13`).
  - cp3: Fast-dLLM v2: top-k k = 4 and 8 × one-per-word and random-paced; PARD = threshold-prefix × co-reveal at τ 0.9; AR anchor Qwen2.5-7B-Instruct; MGSM 200, IFEval 491 (`checkpoint-3/RESULT.md:3, 9-14`).
  - cp4: same Fast-dLLM v2 weights; L2R = threshold-prefix × co-reveal at τ 1.0; PARD = same rule at τ 0.9; PARD replicate on MGSM (400/400 token-identical; see §11). Traces: 400 MGSM, 1,924 FLORES+, 982 IFEval. No E3b arm (`checkpoint-4/RESULT.md:3, 16-17, 47, 59`).
  - LLaDA and Dream are not named in the cp0 to cp4 headers read. The main-comparison LLaDA cells are in `configs/experiments/cp1-llada-*.yaml`.

## 5. Benchmarks

- **Sources and revisions** (`src/dllm_planners/data/benchmarks.py:49-55`; licences `:57-63`):
  - `juletxara/mgsm` @ `b2f13d4`.
  - `google/IFEval` @ `966cd89`.
  - `BSC-LT/IFEval_es` @ `9d595fc`.
  - `li-lab/MMLU-ProX-Lite` @ `e82aafb`.
  - `openlanguagedata/flores_plus` @ `1147e2d` (gated, `:64`).
- **(a) MGSM:**
  - Source `juletxara/mgsm`, split `test`, task `mgsm_native_cot_<lang>` (`benchmarks.py:92, 185, 199`). Native-language chain-of-thought prompts, 0-shot (`benchmarks.py:14-15, 92`).
  - Languages for Experiment A: `LANGS = ("en", "es")` (`benchmarks.py:41`).
  - 250 pairs per language, split 200 main / 50 pilot (`mgsm-cot-0shot-v1.meta.json:385-404`). The 200 is the 250 minus the 50-item pilot (see (d)).
  - The 11-language set `mgsm11-cot-0shot` (`benchmarks.py:42`): bn, de, en, es, fr, ja, ru, sw, te, th, zh. 250 pairs per language, 2,750 items (`mgsm11-cot-0shot-v1.meta.json:281-282`). Main has 200 pairs per language, 2,200 items (`:293-294`).
  - 'Why 200 not 250' is stated in the spec as "the pilot is held out" (`specs/comparison_experiment/spec-final/spec.md:83`; `preregistration.md` §5.8, `spec-final/preregistration.md:275`).
- **(b) FLORES+:**
  - Files `devtest/eng_Latn.jsonl` and `devtest/spa_Latn.jsonl` (`benchmarks.py:86`). Both directions are built; `lang` is the output language (`benchmarks.py:8`). Templates `spanish_bench_flores_en-es` and `spanish_bench_flores_es-en` (`benchmarks.py:88`).
  - Spec: en→es and es→en, 1012 sentences per direction, devtest (`spec.md:76`).
  - Split is devtest only. Counts from `datasets/flores-plus-devtest-v1.meta.json:1045-1059`: 1,012 pairs / 2,024 items built; 50-pair pilot; 962-pair main (1,924 items).
  - Reason for 962: pilot hold-out (`spec.md:83`; `preregistration.md` §5.8).
  - The dev split (997) is "reported" only (`spec-final/deviation-log.md:129`).
- **(c) IFEval and IFEval_es:**
  - English `google/IFEval`, file `ifeval_input_data.jsonl` (`benchmarks.py:83`). Spanish `BSC-LT/IFEval_es`, file `data/test-00000-of-00001.jsonl` (`benchmarks.py:84`). Spec: `google/IFEval` train / `BSC-LT/IFEval_es` test (`spec.md:77`).
  - 541 pairs: 50 pilot, 491 main (`datasets/ifeval-v1.meta.json:580-592`). The keys match across languages (`spec-final/paper-numbers-check.md:29`).
  - 28-pair exclusion: pairs whose instruction asks for a response language other than their own are left out, with their pair (`results/comparison-final/checkpoint-1/RESULT.md:48`; `checkpoint-1/tables/table42.md:5`). Code: `src/dllm_planners/analysis/table37.py:304-315`. The exclusion is NOT in `metrics/broken_words_v2.py`. Its stated source is "preregistration §5" in `checkpoint-4/RESULT.md:82`, which the agent did not find in `spec-final/`.
  - Why 491 and not 541: pilot hold-out, as for MGSM (`spec.md:83`).
- **(d) Pilot split:**
  - Pilot = first 50 keys of a seeded shuffle (`random.Random(20261102)`) of the sorted pair keys; `-main` = all other keys (`benchmarks.py:21-23, 44-45, 310-330`). The pilot is removed from the main analysis by construction (same meta files).
  - Why 50: NOT STATED in code. Spec: "Pilot split: 50 items per benchmark and language" (`spec.md:83`, citing `decisions/02` §3, not read). Purpose: `preregistration.md:286-291`.
  - `pilot_set_sha256`: does not appear in the repo (NOT STATED). The pilot file hash is in `datasets/flores-plus-devtest-v1.meta.json:1051`.
  - Subsample `mgsm-cot-0shot-v1-main-r50s0`: 50 pairs drawn from main, seed 0 (`mgsm-cot-0shot-v1-main-r50s0.meta.json:5-9`).
- **(e) Pair alignment:** `pair` = the id without the language tag, e.g. `mgsm-0042`. Ids are `<bench>-<lang>-<n>` (`benchmarks.py:4-5`). FLORES+ pair keys are `flores-NNNN`.
- **(f) Nemotron 11-language run:** Experiment B is MGSM only, `mgsm11-cot-0shot-v1-main.jsonl`, 200 problems per language. The core runs nine new languages (bn, de, fr, ja, ru, sw, te, th, zh); es and en come from Experiment A (`specs/nemotron_experiment/preregistration.md:54-55`). Experiment A is MGSM 400 samples and FLORES+ 1,924 items (`specs/nemotron_experiment/worker/prompt.md:64`). Nemotron RESULT files were not read for item counts.

## 6. Scoring

- **(a) MGSM, two scorers:**
  - Official: lm-eval `exact_match,flexible-extract`. Strict: `exact_match,strict-match` (`src/dllm_planners/scoring/quality.py:45-49`). "Last number" is a code comment only (`src/dllm_planners/scoring/extractors.py:3`). The lm-eval regex is NOT STATED in the repo.
  - Strict = "La respuesta es N" / "The answer is N" (`specs/comparison_experiment/decisions/02-metrics.md:25`).
  - Custom `final_answer` (`src/dllm_planners/scoring/extractors.py:123-140`): (1) last `\boxed{...}`; else (2) in the last sentence with a number, the last `**bold**` number; else (3) the number after the last `=`; else (4) the first number of that sentence. Text is first cut at the first stop string (`extractors.py:21, 35-42`). Equality uses `abs_tol 1e-6` (`extractors.py:143-146`).
  - `mgsm_final_columns` (`src/dllm_planners/analysis/items.py:708-724`): gold None gives `mgsm_final_correct = None`; no extraction gives 0.0.
  - Primary scorer by experiment:
    - comparison-final: flexible-extract. Decided by Ciro in `specs/comparison_experiment/decisions/02-metrics.md:9`; cited in code `quality.py:45`; reported in `checkpoint-0/RESULT.md:157, 218`.
    - nemotron: `final_answer` primary, flexible-extract secondary (`specs/nemotron_experiment/worker/prompt.md:32`; `extractors.py:12`, "decision 2026-11-28").
    - ft-es: `mgsm_final_correct` primary, flexible-extract secondary (`src/dllm_planners/analysis/ft_es.py:17-18`).
    - paper_gaps: final_answer primary, flexible-extract secondary (`specs/paper_gaps/preregistration.md:122`).
  - CONTRADICTION C5 (MGSM primary in drafts).
- **(b) IFEval:** primary `prompt_level_strict_acc,none`; secondary `prompt_level_loose_acc,none` (`quality.py:51`). Replays lm-eval tasks `ifeval` / `ifeval_es` (`benchmarks.py:104-105`; `src/dllm_planners/scoring/lm_eval_replay.py`). Instruction-level: `inst_level_strict_acc`, `inst_level_loose_acc` (`lm_eval_replay.py:57`).
- **(c) FLORES+ chrF++:** corpus chrF++ via `sacrebleu.metrics.chrf.CHRF(word_order=2)`, char order 6, β = 2 (`src/dllm_planners/analysis/contrasts.py:203-243`). Spec: "sacrebleu CHRF(word_order=2), signature reported" (`spec.md:76`). The signature string: NOT STATED in any results file (grep for `nrefs`, `chrF2++`, `case:mixed` in `results/comparison-final` finds only a worker session log).
- **(d) Library versions:**
  - `pyproject.toml:8` torch 2.9.1; `:9` transformers 4.57.6; `:39` lm-eval[ifeval] 0.4.13; `:40` sacrebleu 2.6.0.
  - `uv.lock:1019-1020` lm-eval 0.4.13; `:2308-2309` sacrebleu 2.6.0; `:2742-2743` torch 2.9.1; `:2820-2821` transformers 4.57.6.
  - Runtime versions recorded only in `results/comparison-final/checkpoint-2/RESULT.md:3`: torch 2.9.1+cu128, transformers 4.57.6, CUDA 12.8, driver 580.178.04.
  - `checkpoint-0/launch-env.txt:1-12` has commit, GPU, dirty flag and Claude version, but no library versions.

## 7. Word-break metric `broken_words@2` ("det2")

- **(a) Word and multi-token:** a word is a maximal `\p{L}+` run (`letter_words`, `src/dllm_planners/metrics/broken_words_v2.py:316-386`; `word_spans` 278-298). Digits and punctuation are not word characters; "bien-estar" is two words and "don't" is "don" + "t" (module docstring, `broken_words_v2.py:66-70`). Multi-token = at least two pieces with non-empty text (`text_pieces` 395-397; `multi = len(real) >= 2`, line 722). Only multi-token words without a skip reason are dictionary-checked (`classify`, line 639). The v1 `\S+` word rule was replaced on 2026-11-08 (`broken_words_v2.py:6-11`).
- **(b) Lexicon:**
  - Spanish Hunspell: 22 `es_*` regional dictionaries, excluding es_UY (`src/dllm_planners/metrics/hunspell.py:46-49`).
  - English: `en_US` + `en_GB` (`hunspell.py:50`). Other languages: de, fr, ru, sw, te (`hunspell.py:51-56`). bn has no Hunspell (`hunspell.py:54`).
  - Lookup: original case, then lowercase; English also maps ’ to ' (`broken_words_v2.py:499-508`).
  - wordfreq used for ZIPF_LANGS = es, en, de, fr, ru, bn (`broken_words_v2.py:200`).
  - `TAU = 1.5`, `TAUS = (1.5, 2.0)` (`broken_words_v2.py:201-202`). A word is known if in Hunspell or `zipf ≥ tau` (`Evidence.known`, `broken_words_v2.py:522-528`).
  - The Zipf scale is NOT STATED in the repo; the code only calls `wordfreq.zipf_frequency` (`broken_words_v2.py:477`; `src/dllm_planners/metrics/words.py:103`).
  - The module docstring calls TAU the primary value "until it is tuned on a development split" (`broken_words_v2.py:110`). No record of tuning on a development split was found (NOT STATED).
  - Spec: "τ_Z is tuned on a development split and frozen; τ_Z ∈ {1.5, 2.0} is reported as sensitivity" (`spec.md:144`).
- **(c) Subtypes and precedence:**
  - `non_word`: a candidate (not in its language's lexicon, not foreign) with no splice (`broken_words_v2.py:644-645`).
  - `splice`: token-boundary split P + S, both parts ≥ `MIN_SPLICE_PART` = 2 characters, via `find_splice` (`broken_words_v2.py:596-614`).
  - `duplicate`: same normalised word as the previous word, adjacent (`is_adjacent`, `broken_words_v2.py:301-303`; `dup` 726-729).
  - `truncation`: a sub-label of non_word only (`broken_words_v2.py:646, 652`).
  - `foreign`: in the other language's lexicon; not broken (`broken_words_v2.py:642`).
  - Precedence: duplicate > splice > non_word (`broken_words_v2.py:664-669`); `broken` = any subtype (`:670`).
- **(d) Exclusions:**
  - `EXCLUDED` = special, cut_by_length, no_letters, other_script (`src/dllm_planners/metrics/words.py:51`; other_script at `broken_words_v2.py:370-371`; cut_by_length 383-385).
  - Skipped but counted in the word denominator, not checked: digits (`words.py:69`; chunk level `broken_words_v2.py:244-255`); url, email, latex (244-255); markup (HTML and code, `_MARKUP_RE` 235, 372-373); acronym (all caps, length ≥ 2; `words.py:71-72`); proper_noun (capitalised, not sentence-initial; `words.py:73-74`; off for German, `broken_words_v2.py:197`).
  - Names are handled only by the proper-noun proxy. Numbers are excluded as digits.
  - Duplicate allowlist: `DUP_ALLOWLIST` (`broken_words_v2.py:206-209`): es = no, sí, muy, ya, casi; en = no, yes, very, that, had, bye. Sentence-initial duplicates are counted (`DUP_SKIP_SENTENCE_START = False`, `broken_words_v2.py:204`).
- **(e) Which subtypes are a "word break" in the analyses:** `analysis/table37.py:7-9` defines WORD BREAKS = non_word + splice, with duplicates left out, attributed to "Ciro, 2026-11-10". The same rule appears in `table37.py:299-300`, `analysis/items.py:1133`, `analysis/nemotron.py:350`, `analysis/ft_es.py:1450, 1488, 1581`, `analysis/checkpoint4.py:15`. The aggregate reports all subtypes (`analysis/broken_words_v2.py:6-11`). Spec defines the rate with all three subtypes (`spec.md:140-143`), and `results-schema.md:187` says "non-word + splice + duplicate". The term "word break" is not in the spec. No decision record for the 2026-11-10 definition was found (NOT STATED). See C6.
- **(f) Rate:** pooled ratio of sums: `analysis/broken_words_v2.py:5-6` ("ratios of sums"); `table37.py:364-365`. Spec: "Rate of a cell = 100 × Σ broken / Σ scored words ... [proposed]" (`spec.md:145`). The per-item-mean sensitivity is not implemented (NOT STATED).
- **(g) Validation status:**
  - Sheets: `results/comparison-final/checkpoint-0/annotation-det2/` has `annotation-es.csv` and `annotation-en.csv` (150 rows each: 100 flagged + 50 unflagged; `annotation-det2/README.md:5`) and `annotation-{es,en}-second.csv` (100 rows each). Columns `row_id,word,context`; no label column; no key files present (`annotation-det2/README.md:1-9`).
  - The README says the det2 sheets were redrawn on 2026-11-11 and the det1 `../annotation/` sheets must not be used (`annotation-det2/README.md:1-9`). Flagged pools: es 10,075, en 8,800 (`annotation-det2/*-SHORTFALL.txt`, missing 0).
  - No `human_labels/` folder exists (cp0 `RESULT.md:53`; cp1 `RESULT.md:139`; cp2 `RESULT.md:104-108`; cp3 `RESULT.md:181`). Table 36 is absent in every checkpoint.
  - Gate: precision ≥ 0.80, recall ≥ 0.80, κ ≥ 0.60 (`spec.md:663-669`; `decisions/02-metrics.md:107-114`).
  - Status: 0 of 50 Spanish human labels exist and there is no English sheet (`decisions/02-metrics.md:114`; `spec-final/paper-numbers-check.md:70`). No waiver found. Gate: not passed, not waived. `open-decisions.md:78` (OD-2) says runs may proceed and only the Q3a.2 and Q3b.1-3 decisions wait.
  - CONTRADICTION C7: checkpoint-1 Table 37 prints "Yes" labels (`checkpoint-1/RESULT.md:1, 48`) while its validation status is "unvalidated" (`RESULT.md:1, 187`).

## 8. Statistics

- **(a) Resampling as implemented:**
  - Main engine `src/dllm_planners/analysis/contrasts.py`: `N_RESAMPLES = 10_000`, `BOOT_SEED = 0`, `CI_LEVEL = 0.95` (`contrasts.py:75-77`). Indices from `np.random.default_rng(seed).choice(n, size=(B, n))` (`contrasts.py:18-22`). Unit = item id; es and en with the same pair are drawn together (`contrasts.py:12-16`). Corpus metrics recomputed on each resample (`contrasts.py:9`). Percentile CI with numpy linear interpolation (`contrasts.py:42`).
  - Seeds averaged per item by default (`contrasts.py:33-38`). Ratios use the mean of log per item (`contrasts.py:39-41`).
  - Stratification by benchmark: optional, one generator per stratum (`contrasts.py:23-30`); `scripts/table37.py:96` defaults to 10,000; `analysis/table37.py:29` says it stratifies by benchmark. Not in the preregistration.
  - P-value: `min(1, 2·min(1+#{t≤0}, 1+#{t≥0})/(B+1))` (`contrasts.py:433-445`). Holm: `holm()` at `contrasts.py:947-957`; `decide_family` at `contrasts.py:960`.
  - 10,000 also in `analysis/ft_es.py:96-97` and `analysis/nemotron.py:38-39` (`SEED = 0`), `analysis/nemotron_smoke.py:78`, and checkpoint 4 via `analysis/checkpoint4.py:419-432` and `scripts/checkpoint4.py:433-434`.
  - Legacy pipeline at 2,000: `analysis/aggregate.py:52-53`; cluster bootstrap by prompt with `random.Random(seed)` (`aggregate.py:137-154`); CI None if fewer than half the replicates defined (`aggregate.py:166-171`); `analysis/paired.py:35-37`; `analysis/report.py:70-71`.
  - Matches the preregistration: 10,000 resamples, seed 0, item as unit, es/en drawn together, corpus metrics recomputed (`specs/comparison_experiment/spec-final/preregistration.md` §2.1, line 17; `spec.md` §2.7, line 171, "[proposed]").
  - Resample counts in RESULT files: 10,000 in checkpoint-0 `:115`; checkpoint-1 `:23, :39, :76`; checkpoint-2 `:65`; checkpoint-3 `:95`; checkpoint-4 `:66`; nemotron checkpoint-1 `:5`, checkpoint-2 `:15`; ft-es checkpoint-1 `:7`, checkpoint-2 `:9`. 2,000, clustered by prompt: checkpoint-0 `:148`; checkpoint-1 `:122`; checkpoint-4 `:138`. 2,000 percentile for Table 35: checkpoint-0 `:40`.
  - Table 43: no bootstrap or CI found in `results/comparison-final/checkpoint-0/tables/table43.md`, `tables/memory.md` or `analysis/smoke.py` (the memory part reports peaks only).
- **(b) Preregistered contrasts:**
  - Main experiment `specs/comparison_experiment/spec-final/preregistration.md` (labels yes / no / reverse / inconclusive, §2.2 lines 27-41; δ values line 44: 5 pp accuracy, 2 chrF++, 1 broken word per 100 words, 10% ratio):
    - Q2.1 (§3, line 65): D = (dLLM−AR)_es − (dLLM−AR)_en; MMLU-ProX accuracy and FLORES chrF++; δ 5 pp / 2 chrF++; family 3 pairs × 2 benchmarks, m = 6; yes side negative.
    - Q2.2 (line 74): mean per-item log(NFE_es / NFE_en) on MGSM-0; δ = log 1.10; m = 2 (m = 1 without Nemotron); yes side positive.
    - Q2.3 G (line 83): G = log time ratio es minus en, MGSM-0 and FLORES; δ = log 1.10; m = 6 (8 with Nemotron); yes side positive.
    - Q2.3 part (i) (line 87): per-language mean log time ratio; own family m = 12 (16 with Nemotron); yes side negative.
    - Q2.4 (line 91): Welch t on log-mean differences, not a bootstrap; labels equivalent / AR faster / dLLM faster / unresolved using ±0.0953; descriptive across B; no family.
    - Q2.6 (line 98): validity gate, not a contrast; kernel share ≥ 0.70 by CI95 lower bound gives passes / borderline / overhead-bound.
    - Q2.8 (line 103): as Q2.1 with Nemotron cells; m = 2; conditional on Nemotron gate.
    - Q2.9 (line 108): interaction of log time ratio at 8-shot vs 0-shot, es minus en, MGSM 100-item subsample; δ = log 1.10; m = 1.
    - Q3a.1 (line 115): DiD of MGSM/FLORES/IFEval scores, k = 4 minus k = 1, es minus en; δ 5 pp / 2 chrF++; tier-1 family m = 5; yes side negative.
    - Q3a.2 (line 122): DiD of pooled broken words; δ = 1; m = 5; yes side positive; precondition: validation gate.
    - Q3a.3 (line 128): E3b gate, not a test: E3b runs unless the 95% CI upper bound of Spanish exposure at k = 4 is below 10%.
    - Q3a.4 (line 132): interpolated score per planner at each cost level; labels tied within δ / top ahead / inconclusive; one-sided α = 0.025/(K−1); K per model at lines 139-143.
    - Q3a.5 (line 146): regret R = S_es(p*_es) − S_es(p*_en); labels carries over / does not carry over / inconclusive; 95th and 5th percentiles; δ 5 pp / 2 chrF++; no family.
    - Q3b.1 (line 153): Δ = BW(one-per-word) − BW(co-reveal), Spanish k = 4; δ = 1; m = 4; guard on score (5 pp or 2 chrF++) attached to Yes.
    - Q3b.2 (line 166): Δ_adj and Δ_plc vs no-adjacent-pair and shifted-boundary placebo; δ = 1; m = 8; five ordered labels (lines 168-173).
    - Q3b.3 (line 176): DiD of broken words, tier 2; δ = 1; m = 4.
    - Q3a.4 and Q3a.5 fix the top planner from the full sample (`preregistration.md` §2.1, line 19; Q3a.5 line 147).
  - Checkpoint 4 `specs/comparison_experiment/checkpoint-4/preregistration.md` (§3, §5):
    - Q1 (line 59): margin_es = score_es(L2R) − score_es(PARD τ 0.9), FLORES+ chrF++; relevance threshold 1 chrF++, δ 1 chrF++; FLORES+ only.
    - Q2 (line 61): interaction = margin_es − margin_en; same benchmark, threshold, δ.
    - Accuracy (MGSM, IFEval): estimates, not tests (lines 96, 168); threshold 2 pp, δ 5 pp (threshold reading line 153).
    - Word breaks: FLORES+ tested with δ = 0.25 (line 167); MGSM and IFEval descriptive.
    - Labels (lines 147-149): relevant / present / below δ / reverse / inconclusive; effect-first precedence (line 151); no-first label printed beside (line 152).
    - Deviations from experiment-1 conventions (lines 170-175): δ 1 chrF++ instead of 2; δ 0.25 instead of 1; effect-first; new thresholds; one tested benchmark, no Holm.
  - Nemotron `specs/nemotron_experiment/preregistration.md`:
    - Paired contrasts (T6), §4 line 70: decoder minus anchor, paired over items, 10,000 resamples, seed 0. Three families: AR → diffusion, L2R → diffusion, Qwen → Fast-dLLM v2 (line 72). No labels, no Holm, no δ.
    - L2R gate (§5, line 76): run L2R in experiment B only if the paired 95% CI of PARD − L2R excludes 0 for es or en.
    - Predictions P1–P5 (§6, lines 84-88); scoring proposed (line 92). The es-minus-en interval for P2 is not computed by the tool (line 90, §11 line 138).
  - FT-es `specs/ft_es_experiment/preregistration.md` (§4 line 69; §5 lines 73-87):
    - Q2 (M2 vs M1, MGSM-es, PARD 0.9): yes if paired 95% CI of tokens per forward lies above 0 and the lower bound of the paired score difference is ≥ −δ; δ = 5 pp. No Holm, no family.
    - Q3 (E3, MGSM-en vs M0): no detectable forgetting if the lower bound of the paired score CI is ≥ −δ.
    - Q4, Q5, Q6 (E7, E5, E2): descriptive curves and interpolation.
    - Predictions Pr1–Pr7 (§7, lines 98-104): hypotheses; scoring not fixed (line 110).
  - Paper gaps `specs/paper_gaps/preregistration.md` (status draft, line 3):
    - H2 replicate (§2, lines 40-46): identical items out of 400 in k = 2 co-reveal.
    - H4 C_L (§3.2-3.3, lines 79-87): C_L = Δ_L − Δ_en for es, de, fr, ru; labels via `decide_family`; δ = 1 word break per 100; no-first precedence; Holm over the family of 4 within each model.
    - H4 word-mix decomposition (§3.4, lines 93-98): descriptive.
    - H3 (§4, line 166): no new test; adds M0 at τ 0.6 and 0.55, declared in ft-es prereg §3.
    - H7 (§5): no cell, no test.
- **(c) Deviations listed in each RESULT.md** (the RESULT files number items under "Deviations and choices"; only items touching a statistic, gate or decision are listed):
  - cp0 item 3 (`checkpoint-0/RESULT.md:218`): MGSM counts from `items.csv` with no interval. Statistic only.
  - cp1 item 5(b): `table37.py scores` now adds percentile 95% intervals per cell. Adds a statistic.
  - cp1 item 8: annotation sheets drawn with det1, not redrawn for det2. Touches the broken-word validation precondition of Q3a.2 and Q3b.
  - cp1 item 9: τ = 0.9 and LLaDA word-break rates are hand arithmetic with no interval. Statistic only.
  - cp1 item 3: LLaDA 25% subsample drawn with `random.Random(0)`. Sample choice.
  - cp2 items 5 and 6: word-break union rows are hand sums; loop-sample rate not computed. Statistic only.
  - cp3 item 6: word-break arithmetic by hand, no interval. Item 4: co-reveal and threshold references from cp1, batches not verified. Reference reuse.
  - cp4 item 6: per-language replicate derived from per-item maps because the script prints only the pooled count. Statistic. Item 9: `lang_fid_*` columns null by design.
  - nemotron cp1 item 8: τ = 2.0 and duplicate rates hand-read, no interval.
  - nemotron cp2 item 3: L2R branch skipped per the gate, with `l2r: skip` in `results/nemotron/checkpoint-1/L2R_DECISION.md`. This applies a decision rule; the file rounds the es interval to [−2.5, 0.0].
  - nemotron cp2 item 6: batch forward sums and τ 2.0 rates hand-read, no interval.
  - ft-es cp1 item 9: contrasts from `ft_report.py`, not `bench.py`. Touches which code computes the contrast.
  - ft-es cp2 item 8: two word-break computations on the official cut were not reconciled; MGSM-only agreement columns left out. Touches a reported statistic.
  - Main deviation log (`specs/comparison_experiment/spec-final/deviation-log.md`): Part 2 (post-preregistration changes) is empty (line 286). Part 1 (lines 257-269) lists 12 pre-preregistration divergences. None of the checkpoint-level statistic changes above is logged in Part 2, although `preregistration.md` §9 (line 317) says any analysis change after approval is a deviation.
- **(d) Descriptive, exploratory, sensitivity (labels in the repo):**
  - Main preregistration: descriptive: Q2.1 MGSM and IFEval (line 72); Q2.2 decomposition and LLaDA/Dream forwards (line 80); Q2.3 MMLU-ProX and IFEval timing (line 85); Q2.9 secondaries (line 112); DT1 adjusted G (line 48). Secondary, no decision value: Q2.2 log(1/content TPF) (line 81); Q3a.1 at k = 2 and 8 (line 120). Exploratory: Q0.1, Q2.5, Q2.7 AR-loop ratio, language fidelity, grammar, output words, truncation, broken-word subtypes (§8, lines 304-313). Sensitivity (§5, lines 268-276): no multiplicity correction and no decision value (§6, line 282).
  - Checkpoint 4 preregistration: FLORES+ tested; accuracy and word breaks on MGSM/IFEval descriptive (§4, §5). Mechanism analysis labelled "Exploratory, not preregistered (Ciro, 2026-11-20)" (§8, line 235). Grammar exploratory (line 73). Sensitivities "reported and not tested" (line 161).
  - Nemotron preregistration: P5 descriptive (line 92); no formal exploratory label.
  - FT-es preregistration: no formal label; D1 and D2 diagnostics "do not answer Q2 on their own" (§6, line 91).
  - Paper gaps: descriptive fertility reading and word-mix decomposition (§3.4); prototype labelled "measured, exploratory, 2,000 resamples" (line 98).
  - RESULT files: cp0 "Descriptive, no label" for the batch-effect check (`RESULT.md:148`); cp1 "descriptive, intervals only" (`:74`); cp4 "Everything here is descriptive" (`:9`); nemotron cp1 and cp2 "descriptive only"; ft-es cp1 and cp2 "descriptive only" (`:3`).

## 9. ft-es fine-tuning (Nemotron-Labs-Diffusion-3B, LoRA)

- **LoRA:** rank r = 32, α = 64, dropout 0.0. Targets: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj, encoder layers only (`src/dllm_planners/training/trainer.py:3, 161-162, 509-525`; `src/dllm_planners/models/nemotron_lora.py:86`). Trainable parameters: 49,414,144 (`results/ft-es/training/runs/m1/manifest.json`, `model.n_trainable`); 182 LoRA layers (`results/ft-es/checkpoint-2/RESULT.md:282`). LoRA dtype fp32 (`manifest.json`, `model.lora_dtype`).
- **Optimizer:** AdamW, betas (0.9, 0.999), eps 1e-8, weight decay 0.0 (`trainer.py:136, 1056`). Weight decay note "pending human review" at `trainer.py:136`.
- **Learning rate:** the run used 5e-5 (manifest `config.lr`; argv `--lr 5e-5`). The code default is 1e-4 (`trainer.py:150`; `scripts/ft_train.py:47`). CONTRADICTION C8.
- **Schedule:** cosine, warmup = ceil(0.03 × H) = 21 steps (`trainer.py:151, 216-217, 1057-1059`).
- **Steps and horizon:** H = 676 = ceil(3 × 7,206 / 32) (`trainer.py:20-21, 213`; manifest). Checkpoints at steps 169, 338, 507, 676 (manifest `regime.checkpoints`).
- **Batch:** effective batch 32 sequences per update, micro-batch 4 (`trainer.py:154-155`; manifest `config.micro_batch`). Gradient accumulation (8 micro-batches per update) is implied by these two values; not stated as a number.
- **Gradient clip:** L2 max norm 1.0 (`trainer.py:170, 1340-1342`).
- **Max sequence length:** 1024, examples not truncated (`trainer.py:156, 733-737`; `src/dllm_planners/training/filter.py:68`).
- **Epochs:** 3; about 3.002 passes per example (manifest `regime.sampler.passes_per_example`). Seed 0 (manifest `config.seed`).
- **Training data:**
  - Teacher: the AR mode of the same weights, `nemotron-labs-diffusion-3b-ar`, greedy, seed 0, 512 new tokens, batch 32 padded (`configs/experiments/ft-es-gen.yaml` header and `max_new_tokens: 512`). Target = AR greedy output up to and including EOS 11 (`src/dllm_planners/training/filter.py:1-30`; `losses.py:1-16`).
  - Source prompts: GSM8K-es (`Danielbrdz/gsm8k-ES`) and Bactrian-X (`MBZUAI/Bactrian-X`) (`src/dllm_planners/training/prompts.py:83-85`). `datasets/es-handwritten-v1.jsonl` is NOT used by the training data path (no reference in `src/dllm_planners/training/`, `scripts/ft_data.py` or `results/ft-es/`).
  - Prompt set `prompts-v1`: 11,587 items (gsm8k-es 6,587 kept after alignment; bactrian-x 5,000 kept) (`results/ft-es/data/data/prompts-v1.counts.json`).
  - Filter order (first match wins): too_long (> 1024), capped (no EOS; 112), empty, not_spanish (999, plus 15 unidentified), wrong_answer (math only, 527). Total rejected 3,984 (`filter.py:1-30`; `results/ft-es/data/data/filter-v1.manifest.json`).
  - Kept: 7,603 = train 7,206 + val 397 (`filter-v1.manifest.json`; `results/ft-es/training/logs/s2s3-chain.txt:6`).
  - Training tokens (prompt + target): 6,135,703 over 676 steps (`results/ft-es/checkpoint-1/RESULT.md:153`).
- **Losses, as coded** (`src/dllm_planners/training/losses.py:1-16`):
  - M1 (standard masked-diffusion loss): `L_M1 = sum CE / p_mask / m_r`.
  - M2 ("PARD-aligned"): `L_M2 = (n_r · L_rand + n_p · L_PARD) / (n_r + n_p)`.
  - L_PARD = NVIDIA self-speculation loss: LK-hybrid on the active set plus CE on the union, temperature 3, K = 200, η = 0.5 (`losses.py:1-16, 59-99`). Active set starts at the PARD frontier f (`losses.py:12-15`). Per-block contribution: `block_contribution` (`losses.py:204-219`).
  - Masks (`src/dllm_planners/training/masks.py:1-31, 58-91`): p_mask = (1 − 1e-3)·t + 1e-3, t ~ U(0,1). Random-branch blocks use u < ρ; PARD blocks u ≥ ρ. ρ = 0.5 (`trainer.py:157`; manifest `regime.loss.rho`). Frontier f uniform in {1..31}.
  - Note: the spec says ρ and PARD-branch details are per the preregistration; not re-checked.
- **Hardware and time:** NVIDIA L4, 22.03 GiB, bf16 base, fp32 LoRA (manifest `hardware.*`, `model.dtype`).
  - M1: 14,851.8 s = 4.13 h (`runs/m1/log.jsonl`, last val `elapsed_s`).
  - M2: 14,986.2 s = 4.16 h (`runs/m2/log.jsonl`).
  - Both runs flagged `diverged=True` by the S1 rule (`results/ft-es/training/logs/s2s3-chain.txt:10,14`).
  - VM total for generation plus both arms: 12.8 L4-h (generation 4.25, M1 4.17, M2 4.21) (`vault/30-experiments/2026-12-04-ft-es-training.md:141`, secondary). Peak memory 11.4 GiB (same note, line 15). Not in any COST.md.
- **Scripts:** `scripts/ft_train.py:40-87` (CLI); `results/ft-es/data/scripts/ftes-s2s3.sh:45-92` (chain: generate, filter, train M1 then M2).

## 10. Compute

- **comparison-final (checkpoints 0 to 4)**, GPU L4 (`results/comparison-final/checkpoint-3/COST.md:45`; `checkpoint-4/COST.md:38`):
  - cp0: 13,857 s = 3.85 L4-h; VM 4.12 h; cap 16 h VM (`checkpoint-0/COST.md:7-9`).
  - cp1: 75,073 s = 20.85 L4-h; VM about 21.3 h; cap 99 h VM. Cumulative 24.7 L4-h of about 270 available (`checkpoint-1/COST.md:7-9, 49`).
  - cp2: 39,268 s = 10.91 L4-h; VM about 11.3 h; cap 36.8 h VM. Cumulative 35.6 (`checkpoint-2/COST.md:7-9, 45-49`).
  - cp3: 52,708 s = 14.64 L4-h; VM about 15.3 h; cap 45.5 h VM. Cumulative 50.25 (`checkpoint-3/COST.md:7-9, 51-56`).
  - cp4: 15,573 s = 4.33 L4-h; VM about 4.6 h; cap 20 h VM. Cumulative 54.58 (`checkpoint-4/COST.md:7-9, 45-51`).
  - Projections in the files are planning figures (e.g. cp2 "6.9 to 15.0 L4-h" at `checkpoint-1/COST.md:42-47`; cp4 "about 5.1 L4-h" at `checkpoint-4/COST.md:18`). Whether the caps are VM or L4 hours is NOT STATED (the files say "h of the cap").
- **nemotron (checkpoints 1 and 2)**, L4:
  - cp1: cap 5.5 L4-h; counted 3.42 L4-h; GPU cells 2.863 h; preflight 0.040 h; CPU 0.175 h (`results/nemotron/checkpoint-1/COST.md:3, 11, 47-49`).
  - cp2: cap 8.5 L4-h; counted 2.79 L4-h; GPU cells 2.521 h; reports about 0.20 h (`results/nemotron/checkpoint-2/COST.md:3, 11-12, 31, 36`).
- **ft-es (checkpoints 1 and 2, evaluation launches only)**, L4 (`results/ft-es/checkpoint-1/RESULT.md:284`):
  - cp1: cap 6.0 L4-h; counted 3.89 L4-h (launch 14:45:04Z to 18:38:26Z); GPU gate 0.659 h; 14 GPU cells 2.291 h; GPU diagnostics 0.591 h; CPU 0.101 h (`results/ft-es/checkpoint-1/COST.md:3-7, 11-25, 34-37`).
  - cp2: cap 2.5 L4-h; counted 1.74 L4-h; GPU cells 1.549 h; CPU 0.079 h (`results/ft-es/checkpoint-2/COST.md:3-14, 30-34`).
  - ft-es training (M1, M2, generation) is not in these COST files (see §9).
- **Planning budget (main experiment):** `specs/comparison_experiment/spec-final/spec.md:26` gives "about 733-778 L4-hours" against "about 260-280 available", marked "[hypothesis: both numbers]". Base 725 h; +8 h pilot cells; upper end adds 27 h FLORES+ bucket and 18 h Qwen second route (`spec.md:26`).
- **Paper-gap runs (H2, H3, H4): prepared, NOT run.**
  - `vault/30-experiments/2026-12-09-paper-gap-runs-plan.md:21` says "Nada corrió todavía" (nothing has run yet). `results/paper-gaps/` does not exist.
  - Planned GPU (plan table lines 27-30): G1 H2 about 0.35 L4-h; G2 H4 Nemotron about 1.6; G3 H4 Fast-dLLM v2 about 1.9; G4 H3 about 1.4 to 1.6 (cap 2.5). Total about 5.3 to 5.5 L4-h (plan line 38, hypothesis).
  - Status: approved by Ciro on 2026-12-09, pending the launch OK (plan lines 27-30). G4 also needs `results/ft-es/checkpoint-2/HUMAN_APPROVED` (plan line 56). `specs/paper_gaps/preregistration.md:3` status "draft".
  - `specs/paper_gaps/run_gpu.sh:34, 138-141` removes `GPU_DONE` before launch and writes it only at the end. No marker exists.

## 11. Two VMs (experiment 1) and token identity

- **Which VM ran what** (as the files state):
  - cp0: "GCP L4 VM", owner not named (`checkpoint-0/RESULT.md:3`).
  - cp1: "GCP L4 VM", owner not named in its own RESULT (`checkpoint-1/RESULT.md:3`). cp2, cp3 and cp4 attribute cp1 cells to "Ciro's VM" (`checkpoint-2/RESULT.md:119`; `checkpoint-3/RESULT.md:21, 115, 204`; `checkpoint-4/RESULT.md:46, 241`).
  - cp2: "Franco's GCP L4 VM", driver 580.178.04 (`checkpoint-2/RESULT.md:3`). Its co-reveal k = 2 cells were not rerun; their run dirs are on Ciro's VM (`checkpoint-2/RESULT.md:13, 119`).
  - cp3: "Franco's GCP L4 VM" (`checkpoint-3/RESULT.md:3`). Co-reveal k = 4 and 8 and τ 0.9 reused from cp1 on Ciro's VM (`checkpoint-3/RESULT.md:21, 204`).
  - cp4: "Franco's GCP L4 VM" (`checkpoint-4/RESULT.md:4`). Launch-env shows `/home/franco/.local/bin/uv`. RESULT: "same machine, as far as the records show" and "I did not compare instance ids" (`checkpoint-4/RESULT.md:41`). Expected VM: "Franco's, where checkpoint 3 ran" (`specs/comparison_experiment/checkpoint-4/preregistration.md:269`).
  - nemotron cp1, cp2 ("L4 VM") and ft-es cp1, cp2 ("L4 VM"): owner not named (`results/nemotron/checkpoint-{1,2}/RESULT.md:3, 5-6`; `results/ft-es/checkpoint-{1,2}/RESULT.md:3`).
- **Token identity and replicates (measured unless marked):**
  - Cross-VM identity: NOT measured. cp4 says the 400/400 replicate does not answer it, because both runs are on the same machine (`checkpoint-4/RESULT.md:43-45`). cp2 (`checkpoint-2/RESULT.md:126`) and cp3 (`checkpoint-3/RESULT.md:206`) record cross-VM identity as a hypothesis.
  - cp4 PARD replicate vs cp3, same machine: 400/400 token-identical (es 200/200, en 200/200) (`checkpoint-4/RESULT.md:1, 30-36`). Same decoding-code diff between c1f400e and add67c9 (`checkpoint-4/RESULT.md:40`).
  - cp0 check (d), B = 16 vs B = 1, τ 0.9, cache on, 48 items per language: es 4/48 (0.083), en 14/48 (0.292). Cache off: es 8/48, en 16/48 (`checkpoint-0/RESULT.md:16-17`).
  - cp0 keep vs drop, B = 16: es 35/48 (0.729), en 36/48 (0.750) (`checkpoint-0/RESULT.md:72-73`).
  - cp0 batch effect, both languages, 100 items: k = 1 16/100 identical; k = 4 8/100 (`checkpoint-0/RESULT.md:164`).
  - cp0 Qwen AR, B = 1 vs B = 16, 48 items: es 24/48, en 19/48 (`checkpoint-0/RESULT.md:143`).
  - Cause of batch dependence (bf16 numerics, batch shape): hypothesis, not isolated (`checkpoint-0/RESULT.md:141`).
  - The decision and review folders contain no replicate or keep-vs-drop measurement beyond these.

---

## CONTRADICTIONS (consolidated)

- **C1. Nemotron size.** Specs say Nemotron-Labs-Diffusion-**8B**: `specs/comparison_experiment/spec-final/spec.md:19, 57`; `spec-claude/spec.md:55, 567`; `decisions/03-models.md:22, 62`; `checkpoint-4/preregistration.md:307`. The registry, all `nemo-*.yaml`, `specs/nemotron_experiment/preregistration.md`, and `results/ft-es-c1-mgsm-en/report.json:5` use the **3B** (`configs/models.yaml:111-130`). `spec-final/paper-numbers-check.md:37` lists "3B 7.66 GB". No 8B result was found in the files read. The 8B revision is not pinned (`spec-final/open-decisions.md:82`, OD-4).
- **C2. Batch size of quality runs.** Spec §2.4: all quality runs at batch 1 (`spec.md:93`). Configs and RESULT: Fast-dLLM v2 quality cells at batch 16 (`cp1-main-mgsm.yaml:14-18`; `checkpoint-0/RESULT.md:3`). LLaDA at batch 1.
- **C3. Forwards per word.** Schema: Σ `nfe_total` / Σ `out_words`, which includes prefill (`results-schema.md:219, 287`; `deviation-log.md:45`). Code: (decode + commit) / out_words, prefill separate (`analysis/items.py:51-63, 414-421`, dated 2026-11-07). `analysis/ft_es.py:19-24, 230-231` uses `nfe_gen`.
- **C4. "Tokens per forward".** Three definitions: `tpf_content` (schema; `nfe_to_last_content`); `kept_tokens_per_reveal_fwd` = n_content / n_content_fwds (`items.py:49-50`); cp4 "dose" = Σ n_content / Σ n_content_fwds (`analysis/checkpoint4.py:49, 718-722`). `tpf_raw` numerator in the schema is `out_tokens_raw` (`results-schema.md:218`), while `items.py:48` uses `n_revealed`, not defined in the files read.
- **C5. MGSM primary scorer.** `decisions/02-metrics.md:9` and `quality.py:45`: flexible-extract primary. `specs/comparison_experiment/drafts/questions-v3.md:34` and `drafts/review-e3-v1.md:22`: lenient last-number primary. Which is superseded was not checked.
- **C6. Word-break definition.** Spec and schema include duplicates (`spec.md:140-143`; `results-schema.md:187`). Analysis code excludes them (`table37.py:7-9`; `items.py:1133`). The cp1 all-subtype figure is reported only as "Old metric, all subtypes" (`checkpoint-1/RESULT.md:55`).
- **C7. Validation gate.** Gate not passed (no human labels), but cp1 Table 37 prints "Yes" (`checkpoint-1/RESULT.md:1, 48`) while calling the metric "unvalidated" (`RESULT.md:1, 187`). Spec: the rate feeds a decision only if the gate passes (`spec.md:144, 663-669`).
- **C8. Learning rate.** Code default 1e-4 (`trainer.py:150`; `scripts/ft_train.py:47`); run 5e-5 (manifest; `vault/30-experiments/2026-12-04-ft-es-training.md:31`, secondary, which says "elegido en S1"; the S1 smoke evidence was not read).
- **C9. Tier-1 budget.** The spec headline is "≈ 733-778" (`spec.md:26`), with 725 as base before the +8 h pilot add-on. Both hypothesis-marked.
- **C10. H3 cost.** `specs/paper_gaps/preregistration.md:182` says "about 0.29 L4-hours (M0's τ 0.9 cell took 512 s with load)". 512 s = 0.142 h, which matches checkpoint-1 COST's es-m0 0.142 h. The plan gives 1.4 to 1.6 L4-h for G4 (`vault/30-experiments/2026-12-09-paper-gap-runs-plan.md:30`).
- **C11. Replicate meaning.** `specs/comparison_experiment/checkpoint-4/preregistration.md:226` says a full match means "cross-VM runs are reproducible". `checkpoint-4/RESULT.md:41-45` says the replicate ran on the same machine.
- **C12. Shifted-boundary.** Spec description (`spec.md:497`) differs from the code (`grouping.py:106-153`), as noted in §4(f).
- **C13. Pilot IFEval exclusion source.** `checkpoint-4/RESULT.md:82` cites "preregistration §5" for the 28-pair exclusion; not found in `spec-final/`.
- **C14. R3 status.** `analysis/word_rule_agreement.py:8-11` says the tool "has not been run on any real trace yet"; `checkpoint-0/RESULT.md:194-200` reports it on 9 real pilot cells. The docstring is stale.
- **C15. MGSM chat template.** `benchmarks.py:92` says "no chat template"; `specs/comparison_experiment/decisions/04-benchmarks.md:31` says chat template. Both can hold (the harness wraps the text at `benchmarks.py:14-15`), but the wording conflicts.
- **C16. spaCy wheel.** `pyproject.toml:34` pins `ca-core-news-sm==3.8.0` (a Catalan model); `benchmarks.py:121` names `es_core_news_sm` for the Spanish checker. Probably a typo; not verified.
- **C17. Bootstrap resample count.** The preregistration says 10,000 for every paired bootstrap (`spec-final/preregistration.md` §2.1 line 17). Legacy `analysis/aggregate.py:52` and several RESULT rate CIs use 2,000 (checkpoint-0 `:148`; checkpoint-1 `:122`; checkpoint-4 `:138`). No deviation is logged in deviation-log Part 2.
- **C18. RNG stream.** `analysis/aggregate.py:147-148` uses `random.Random(seed)`; `contrasts.py:18-22` uses numpy `default_rng(seed)`. Both are "seed 0". The preregistration does not name a generator.
- **C19. P-value formula.** `spec-final/preregistration.md` §2.2 line 26: 2 × min(share ≤ 0, share ≥ 0), floored at 1/10,000. `contrasts.py:433-445`: 2·min(1+#, 1+#)/(B+1), no floor. Minimum ≈ 2/10,001.
- **C20. Yes-label rule.** Preregistration §2.2 line 29 requires Holm-adjusted p < 0.05. `contrasts.py:47-49` describes Yes as the 95% CI on the predicted side, with Holm for yes/reverse. cp1 Table 37 (`RESULT.md:42`) calls it "Yes" on the CI alone, with no Holm family stated.
- **C21. FT-es status.** `specs/ft_es_experiment/preregistration.md:3` says "draft, not frozen"; §7 (lines 106-108) says predictions not written. cp1 is nonetheless DONE and HUMAN_APPROVED.
- **C22. FT-es "descriptive only" vs verdicts.** cp1 RESULT:3 and cp2 :3 say "descriptive only". The same cp1 file reports automatic Q2 and Q3 verdicts (`RESULT.md:54-71, 124-126, 357`).
- **C23. Deviations vs preregistration §9.** §9 (line 317) says analysis changes after approval are deviations. cp1 item 5(b) and item 9 changed or added statistics, and deviation-log Part 2 has no entry.
- **C24. Paper-gap resamples.** `specs/paper_gaps/preregistration.md` §1 line 13 says 10,000; §3.4 line 98 prototype uses 2,000 (labelled exploratory).
- **C25. Dtype.** `models.yaml` gives `bfloat16` for Nemotron and `auto` for others, but no code reads `default_dtype`; the effective dtype is `cfg.dtype` (`runs/config.py:65, 297-301`). Same on the L4.
- **C26. Comment typo.** `configs/experiments/nemo-a-mgsm.yaml:8` says "top-k k = 4 and 5"; its cells use k = [4, 2] (`nemo-a-mgsm.yaml:32`).
- **C27. Label.** `Threshold` labels the forced argmax "forced_min" (`count.py:258`).
- **C28. Table 43 CI.** The claim that Table 43 CIs use 2,000 resamples is not supported by the table or `analysis/smoke.py`.

## NOT STATED (consolidated)

- Final comparison config name (no file calls one final).
- GPU count (only "NVIDIA L4, 22.0 GiB visible").
- Literal config keys `gen_length`, `block_length`, and the `steps32/128/512` strings (generated slugs only).
- Whether the Fast-dLLM 7B tokenizer is byte-identical to the 1.5B (YAML comment only).
- Nemotron 8B revision pin (OD-4). Nemotron 3B used throughout the code.
- LLaDA batch size beyond the header "batch 1".
- Dream: not checked (out of scope for this sheet).
- lm-eval flexible-extract regex (code comment only).
- chrF++ sacrebleu signature string in any results file.
- `pilot_set_sha256` field (not in the repo).
- Reason for the 50-item pilot size (purpose only).
- Runtime library versions for cp0, cp1, cp3, cp4 (only cp2 records them).
- Zipf scale definition; any record of τ tuning on a development split.
- Table 36 human labels (none exist); κ, precision, recall (none).
- Which VM ran cp0, the nemotron runs and the ft-es runs (owner not named).
- Decision record for the 2026-11-10 word-break definition (only cited in `table37.py:7`).
- Whether the cp1 Table 37 "Yes" labels were Holm-adjusted.
- The main preregistration's approval SHA (`preregistration.md:4` blank).
- Per-item-mean sensitivity for the broken-word rate (not implemented).
- The es-minus-en interval for Nemotron P2 and the scoring of FT-es Pr1–Pr7.
- Whether Table 35's 2,000-resample CI matches `scripts/fertility.py` (function default read, script not run).
- Number of Nemotron items per language beyond the counts in §5(f).
- Stratification by benchmark in ft-es, Nemotron and checkpoint-4 calls (not checked at call sites for Nemotron).
