# Nemotron Experiment (A: es/en control, B: per-language MGSM curve) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build everything needed to run experiment A (Nemotron-Labs-Diffusion-3B vs its own AR mode, es/en, MGSM + FLORES+) and experiment B (MGSM in 11 languages, AR mode + PARD) on the L4 VM: the Nemotron adapter with left-padded batching, the 11-language MGSM dataset, broken words in 6 more languages, a per-language token-cost table, the extractor evaluation, the GPU smoke and parity suite, the experiment specs and the worker material.

**Architecture:**
- Nemotron gets two registry keys over the same weights: a block-diffusion key and an AR key.
- Each key has a B = 1 adapter for the existing single-sample loop (`decoding/loop.py`), used for parity, and a batched path with left padding.
  - The batched path runs blocks of 32 that start at the prompt end, aligned across rows by the left padding.
  - The pad mask is injected through a registered attention function, because the remote diffusion branch passes no mask.
- Data, metrics and analysis tasks are independent of the model tasks and run in parallel.

**Tech Stack:** Python 3.11, torch 2.9.1, transformers 4.57.6 (or a separate environment, Task 1), lm-eval 0.4.13, spylls + wordfreq, pytest, ruff, uv.

**Spec:**
- `vault/10-research/investigations/2026-11-26-nemotron-language-curve-design.md` (v4, approved by Ciro 2026-11-27).
- Background: `vault/10-research/investigations/2026-11-25-nemotron-next-steps.md` §3 (Nemotron vs Fast-dLLM v2) and §8 (smokes).
- Remote code: `nvidia/Nemotron-Labs-Diffusion-3B` @ `0d51902da1f8869f83413ce642fab402fa5641e0`, `modeling_nemotron_labs_diffusion.py` (identical blob in 3B and 8B):
  - `generate` L380-529;
  - `ar_generate` L534-623;
  - `_get_transfer_index` L835-861.
  - `modeling_ministral.py` L168-178 is the diffusion branch with mask `None`.

## Global Constraints

**Model facts** (`config.json` and tokenizer at the pinned revision, read 2026-11-27):
- model and loader: `model_type: nemotron_labs_diffusion`, `AutoModel`, `trust_remote_code=True`, bf16;
- shape: 26 layers, hidden 3072, 32 heads, 8 KV heads, head_dim 128;
- tokenizer: `block_size` 32, `mask_token_id` 100, EOS `<|im_end|>` = 11, BOS 1, `pad_token_id` None. Pad with id 0 (`<unk>`).

**Decoding:**
- Blocks of 32 start right after the prompt.
- The first position of each block is the argmax of the causal pass over the prompt (block 0) or over the previous committed block. That pass is the commit forward.
- Native threshold rule: `conf >= tau` with the top-1 forced. Our planners keep their own rules (`ThresholdPrefix`: `conf > tau` leading run).
- NFE is counted in the loop: prefill + decode + commit.

**Experiment settings:**
- `max_new_tokens = 512` (a multiple of 32), greedy, seed 0, trace top-K 5.
- Decoders:
  - experiment A: AR, L2R (`threshold-prefix` tau 1.0), PARD (`threshold-prefix` tau 0.9), `topk` k 2, `topk` k 4, all co-reveal.
  - experiment B: AR, PARD; L2R only if A shows PARD ≠ L2R.

**Datasets:**
- MGSM is the existing `mgsm-cot-0shot-v1-main` pairs. The new 11-language set is a new name, `mgsm11-cot-0shot`, with the same pair keys and split.
- FLORES+ is the existing `flores-plus-devtest-v1-main`.
- No IFEval.

**Process (`AGENTS.md`):**
- Branch `cv/feat-nemotron-experiment`.
- Conventional Commits, no AI co-author trailers.
- The registry is a shared contract, so the branch goes to a PR with one human review.
- Subagents run only the tests their task touches; the lead runs `uv run pytest` and `uv run ruff check .` once at the end.
- No GPU job, and no download above 2 GB (the 3B weights are 7.76 GB), without Ciro's OK.

**What must not change:**
- es/en scores and `broken_words@2` counts of experiment 1 (same stamp, same counts on the existing fixtures).
- The sha256 of every existing dataset file.
- The Fast-dLLM v2 batched path.

## Review Focus

1. **Pad leakage.** A padded row must decode exactly as the same row alone in fp32 (pad tokens never attended, RoPE positions per row). Owned by Task 4.
2. **Mode flag left wrong.** After an AR call, a diffusion call, or an exception in either, every layer's `self_attn.diffusion_lm` must be back to its prior value. The remote `ar_generate` never restores it. Owned by Tasks 2 and 3.
3. **Block alignment.** For prompts whose length is not a multiple of 32, block 0 must start at the prompt end with position 0 set by the prefill argmax. It must not be aligned to absolute multiples of 32, which is the Fast-dLLM v2 rule. Owned by Task 2.
4. **EOS semantics.** The official `generate` cuts at the latest first-EOS only when every row has an EOS. Parity therefore compares tokens up to each row's first EOS, and NFE is compared per row. Owned by Tasks 2 and 10.
5. **Language coverage.** `broken_words@2` must raise for ja, zh and th, not return zero words. `mgsm11` must contain every one of the 11 languages for every pair, or `select_items` misaligns pairs. Owned by Tasks 6 and 7.

## Execution waves

| Wave | Tasks (parallel within a wave, each in its own worktree) |
|---|---|
| 1 | Task 1 (registry, loader, windows); Task 6 (mgsm11 dataset); Task 7 (broken words, 6 languages); Task 8 (token cost); Task 9 (extractor evaluation tooling) |
| 2 | Task 2 (diffusion adapter, B = 1); Task 3 (AR adapter, B = 1) |
| 3 | Task 4 (batched decode with left padding, both modes) |
| 4 | Task 5 (bench and speed integration); Task 11 (specs and worker material); Task 12 (report tables and plots) |
| 5 | Task 10 (GPU parity, padding and smoke suite). Run on the VM by an agent, with Ciro's OK |

---

### Task 1: Registry entries, loader and prompt-aligned windows

**Files:**
- Modify: `configs/models.yaml`, `src/dllm_planners/models/registry.py` (only if a field needs validation), `src/dllm_planners/decoding/windows.py`, `tests/unit/test_registry.py`, `tests/unit/test_registry_ar.py`.
- Create: `src/dllm_planners/models/nemotron.py` (constants, loader, mode switch), `tests/unit/test_nemotron_windows.py`, `tests/unit/test_nemotron_mode.py`, `tests/support/stub_nemotron.py`.

**Interfaces:**
- Produces:
  - Registry key `nemotron-labs-diffusion-3b`: `hf_id: nvidia/Nemotron-Labs-Diffusion-3B`, `revision: 0d51902da1f8869f83413ce642fab402fa5641e0`, `mask_token_id: 100`, `paradigm: block-diffusion`, `loader: AutoModel`, `trust_remote_code: true`, `default_dtype: bfloat16`.
  - Registry key `nemotron-labs-diffusion-3b-ar`: same `hf_id`/`revision`, `paradigm: autoregressive`, `trust_remote_code: true`, `same_weights_as: nemotron-labs-diffusion-3b`, `pairs: {nemotron-labs-diffusion-3b: {stop_ids: [11], prompt: dllm-ids}}`.
  - In `models/nemotron.py`: constants `BLOCK = 32`, `MASK_ID = 100`, `STOP_ID = 11`, `BOS_ID = 1`, `PAD_ID = 0`.
  - `load_nemotron(entry: dict, dtype: torch.dtype, *, device: str = "cuda") -> tuple[Any, PreTrainedTokenizerBase]`: model in eval mode.
  - `diffusion_mode(model, on: bool) -> ContextManager[None]`: sets `layer.self_attn.diffusion_lm` on every layer that has it, and restores each layer's previous value on exit, including on exception.
  - `decoding/windows.py`: `PromptAlignedBlocks(block: int = 32)`, with the same call interface as `AbsoluteAlignedBlocks`. One window per block. Block j covers `[n + 32*j, n + 32*(j+1))` for prompt length `n`.
  - `tests/support/stub_nemotron.py`: `StubNemotronModel`. A deterministic CPU stand-in with `.encoder.layers[i].self_attn.diffusion_lm`, `forward(input_ids, past_key_values=None, use_cache=False, use_causal_mask=False, attention_mask=None, position_ids=None)` returning `.logits` and `.past_key_values`, and `.calls` counting forwards by kind. Tasks 2-4 use it.

- [ ] **Step 1: Write the failing tests**

```python
# tests/unit/test_nemotron_windows.py
def test_blocks_start_at_prompt_end():
    w = PromptAlignedBlocks(32)
    wins = list(w(prompt_len=45, max_new_tokens=64))
    assert [(x.start, x.end) for x in wins] == [(45, 77), (77, 109)]

# tests/unit/test_nemotron_mode.py
def test_diffusion_mode_restores_on_exception():
    m = StubNemotronModel(n_layers=3, diffusion_lm=True)
    with pytest.raises(RuntimeError):
        with diffusion_mode(m, on=False):
            assert all(not l.self_attn.diffusion_lm for l in m.encoder.layers)
            raise RuntimeError
    assert all(l.self_attn.diffusion_lm for l in m.encoder.layers)

# tests/unit/test_registry_ar.py (new case)
def test_same_weights_ar_key_may_use_remote_code():
    e = get_entry("nemotron-labs-diffusion-3b-ar")
    assert e["paradigm"] == "autoregressive" and e["trust_remote_code"] is True
    assert e["same_weights_as"] == "nemotron-labs-diffusion-3b"
```

Adapt the `AbsoluteAlignedBlocks` call signature in the windows test to whatever `decoding/windows.py` exposes. The assertion values stay as written.

- [ ] **Step 2: Run them to verify they fail**

Run `uv run pytest tests/unit/test_nemotron_windows.py tests/unit/test_nemotron_mode.py tests/unit/test_registry_ar.py -v`. Expected: FAIL (missing names or keys).

- [ ] **Step 3: Implement**

Add the YAML entries, the constants, `load_nemotron`, `diffusion_mode`, `PromptAlignedBlocks` and the stub. In `test_registry_ar.py`, relax the `trust_remote_code: false` rule only for entries that carry `same_weights_as`.

- [ ] **Step 4: Run the tests to verify they pass**

Same command. Expected: PASS. Also run `uv run pytest tests/unit/test_registry.py -v`.

- [ ] **Step 5: Load check on 4.57.6 (CPU, tiny random weights; no weight download)**

Build the config with `AutoConfig.from_pretrained(hf_id, revision=..., trust_remote_code=True)`, shrink it to 2 layers and hidden size 64, and call `AutoModel.from_config(..., trust_remote_code=True)`. Then run one `generate(..., block_length=32, threshold=0.9)` and one `ar_generate(...)` call. Put the result in the commit message:
- If it fails on 4.57.6, stop and report. The fallback (a separate environment) is Ciro-approved but needs its own plan step.
- Do not change the repo pin.

- [ ] **Step 6: Commit**

`feat(models): register Nemotron-Labs-Diffusion-3B (dLLM and same-weights AR keys), loader, mode switch, prompt-aligned blocks`

---

### Task 2: Nemotron diffusion adapter (B = 1)

**Files:**
- Modify: `src/dllm_planners/models/nemotron.py`, `src/dllm_planners/runs/profiles.py` (`NEMOTRON_PROFILE` for the B = 1 loop only; the batch loader is added in Task 4).
- Create: `tests/unit/test_nemotron_adapter.py`, `tests/oracle/test_nemotron_tiny_parity.py`, `tests/support/native_threshold.py` (a test-only `NativeThreshold(tau)` planner: `conf >= tau` over all candidates, top-1 always kept).

**Interfaces:**
- Consumes (Task 1): `load_nemotron`, `diffusion_mode`, `PromptAlignedBlocks`, `StubNemotronModel`, constants.
- Produces: `NemotronAdapter(model, *, top_k: int = 5)`, implementing `decoding/protocols.ModelAdapter`:
  - `spec = ModelSpec(name="nemotron-labs-diffusion", mask_id=100, stop_ids=(11,), native_block=32, logit_shift=False)`.
  - `prefill(prompt_ids) -> Prefill`: causal pass with diffusion off, KV cache kept, and the forced token at position `n` with reason `REASON_PREFILL_ARGMAX`.
  - `forward_window(state, window) -> StepView`: diffusion on, the block's 32 positions against the cache, `use_cache=False`. Candidates are the block's masked positions. `conf` is the softmax probability of the argmax, as in `_get_transfer_index` L845-846.
  - `after_window(state, window) -> Commit`: causal pass over the committed block, updating the cache. The forced token at the next block's first position has reason `REASON_COMMIT_ARGMAX`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/unit/test_nemotron_adapter.py
def test_first_block_position_comes_from_prefill():
    m = StubNemotronModel(n_layers=2)
    res = decode(NemotronAdapter(m), build_planner("threshold-prefix", tau=1.0),
                 PromptAlignedBlocks(32), stop, prompt_ids=list(range(2, 47)), max_new_tokens=64)
    prefill = res.steps[0]                      # the prefill step record
    assert prefill.role == "prefill" and prefill.chosen == [45]

def test_l2r_forwards_by_role():
    # 64 new tokens, stub never emits the stop: 2 blocks, position 0 of each forced
    # (prefill for block 0, commit for block 1), 31 L2R decode forwards per block
    res = ...  # as above
    assert res.nfe_by_role["prefill"] == 1
    assert res.nfe_by_role["decode"] == 62
    assert res.nfe_by_role["commit"] >= 1       # 1 between the blocks; whether the loop
                                                # also commits after the last block follows
                                                # decoding/loop.py L286-287 and is pinned
                                                # here with == once read

def test_modes_restored_after_each_call():
    m = StubNemotronModel(n_layers=2, diffusion_lm=True)
    a = NemotronAdapter(m)
    a.prefill([1, 2, 3])
    assert all(l.self_attn.diffusion_lm for l in m.encoder.layers)
```

`tests/oracle/test_nemotron_tiny_parity.py` (tiny random real remote code, fp32, CPU; skip if the remote `.py` files cannot be fetched):

```python
@pytest.mark.parametrize("tau", [0.9])
def test_loop_matches_official_generate_tiny(tau):
    # our loop with NativeThreshold(tau) (tests/support/native_threshold.py: conf >= tau over
    # all candidates, top-1 always kept; experiment planners are NOT changed) vs
    # model.generate(prompt, max_new_tokens=64, block_length=32, threshold=tau):
    # identical tokens up to the first EOS; our decode-forward count == the official nfe
    # minus its commit forwards (official nfe = denoise steps + 1 commit per block; it does
    # not count the prompt prefill, L414-424, L476, L511)
```

- [ ] **Step 2: Run them to verify they fail.** Run `uv run pytest tests/unit/test_nemotron_adapter.py tests/oracle/test_nemotron_tiny_parity.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement `NemotronAdapter`**, plus the B = 1 `NEMOTRON_PROFILE` with `make_windows=PromptAlignedBlocks(32)` and a `max_new_tokens % 32 == 0` check. The native `>=` rule enters only through the parity test planner; experiment planners are unchanged.
- [ ] **Step 4: Run them to verify they pass.** Same command. Expected: PASS. The oracle test may skip offline, but it must pass at least once on a machine with network access before Task 4 starts.
- [ ] **Step 5: Commit.** `feat(models): Nemotron diffusion adapter for the single-sample loop, tiny-model parity with the official generate`

---

### Task 3: Nemotron AR-mode adapter (B = 1)

**Files:**
- Create: `src/dllm_planners/models/nemotron_ar.py`, `tests/unit/test_nemotron_ar_adapter.py`.
- Modify: `tests/oracle/test_nemotron_tiny_parity.py` (add the AR case), `src/dllm_planners/runs/profiles.py` (`NEMOTRON_AR_PROFILE`, loop engine).

**Interfaces:**
- Consumes (Task 1): `load_nemotron`, `diffusion_mode`, constants, the stub.
- Produces: `NemotronARAdapter(model, *, top_k: int = 5)`, a `ModelAdapter` that writes one token per window, the same way `models/ar.ARAdapter` uses `OneSlotWindow`.
  - It calls `model.encoder(...)` and then `model.diffusion_head(...)` with diffusion off, explicit `position_ids` and `cache_position`, and a `DynamicCache`, exactly as `ar_generate` L563-619.
  - It restores the mode flags on exit.

- [ ] **Step 1: Write the failing tests.** Unit: one forward per generated token, plus a prefill that forces the first token; flags restored. Oracle: tiny model, our loop vs `model.ar_generate(prompt, max_new_tokens=64)`, identical tokens up to the first EOS.
- [ ] **Step 2: Run them to verify they fail.** Run `uv run pytest tests/unit/test_nemotron_ar_adapter.py tests/oracle/test_nemotron_tiny_parity.py -k ar -v`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them to verify they pass.**
- [ ] **Step 5: Commit.** `feat(models): Nemotron same-weights AR adapter, tiny-model parity with ar_generate`

---

### Task 4: Batched decode with left padding (diffusion and AR)

**Files:**
- Create:
  - `src/dllm_planners/models/nemotron_attention.py`: the padded attention function and its registration;
  - `src/dllm_planners/models/nemotron_batch.py`: the batch adapter and the batched loop for both modes;
  - tests `tests/unit/test_nemotron_padding.py`, `tests/oracle/test_nemotron_tiny_batch.py`.
- Modify: `src/dllm_planners/runs/profiles.py` (`batch_loader` on both Nemotron profiles).

**Interfaces:**
- Consumes (Tasks 1-3): adapters, constants, `PAD_ID = 0`, `diffusion_mode`.
- Produces:
  - `register_padded_attention() -> str`. It registers an attention function in `transformers.AttentionInterface` (verify the name exists in 4.57.6). The function uses a key-padding mask held on the module for the current forward, combined with the mask the caller passes, which is `None` in the diffusion branch and a causal 4D mask in the causal branch. It returns the implementation name to set on `model.config._attn_implementation`.
  - `decode_batch_nemotron(model, prompts: list[list[int]], max_new_tokens: int, *, mode: Literal["diffusion", "ar"], planner=None, finished_rows: Literal["keep", "drop"] = "keep", record_steps: bool = True) -> <same per-row result type as decoding/batch_loop.decode_batch>`, so that `bench/execute._run_batched_cell` can call either function through the profile.
  - Left padding with `PAD_ID`, `position_ids` per row (`cumsum(mask) - 1`, clamped at 0), and the pad mask applied in every forward. Blocks are aligned because every prompt ends at the same index.
  - `bucket_by_length(prompts) -> list[list[int]]`: the fallback that groups prompt indices with equal length, chunked to the batch size.

- [ ] **Step 1: Write the failing tests**

```python
# tests/oracle/test_nemotron_tiny_batch.py  (tiny real remote code, fp32, CPU)
@pytest.mark.parametrize("mode", ["diffusion", "ar"])
def test_padded_rows_match_b1(mode):
    prompts = [rand_prompt(n) for n in (7, 19, 40, 33)]   # different lengths
    pard = build_planner("threshold-prefix", tau=0.9) if mode == "diffusion" else None
    batched = decode_batch_nemotron(m, prompts, 64, mode=mode, planner=pard)
    single = [decode_batch_nemotron(m, [p], 64, mode=mode, planner=pard)[0] for p in prompts]
    for b, s in zip(batched, single):
        assert b.tokens_to_first_stop == s.tokens_to_first_stop and b.nfe_by_role == s.nfe_by_role

def test_artificial_padding_keeps_logits():
    # same prompt alone vs with 13 pad tokens on the left: max |Δlogit| on real positions < 1e-4 (fp32)
    ...

# tests/unit/test_nemotron_padding.py
def test_bucket_by_length_groups_equal_lengths():
    assert bucket_by_length([[1]*5, [1]*7, [1]*5], batch=16) == [[0, 2], [1]]
```

- [ ] **Step 2: Run them to verify they fail.** Run `uv run pytest tests/unit/test_nemotron_padding.py tests/oracle/test_nemotron_tiny_batch.py -v`.
- [ ] **Step 3: Implement** the attention function, the batch adapter and the loop. Reuse the per-row bookkeeping of `decoding/batch_loop.py` (`_forced_step`, `_record_commit`, `StepRow` construction) by importing it or extracting it, without changing Fast-dLLM v2 behaviour.
- [ ] **Step 4: Run them to verify they pass.** Also run `uv run pytest tests/oracle/test_batch_loop_vs_official.py tests/integration/test_batch_loop_planner.py -v`. The Fast-dLLM v2 path must stay green.
- [ ] **Step 5: Commit.** `feat(models): left-padded batched decoding for Nemotron (diffusion and AR) with a key-padding attention mask`

---

### Task 5: Bench, run-config and speed integration

**Files:**
- Modify:
  - `src/dllm_planners/bench/spec.py`: allow `{kind: autoregressive, engine: batched}` only for profiles with a batched AR decoder.
  - `src/dllm_planners/bench/execute.py`: dispatch the batched cell to the profile's batch decoder.
  - `src/dllm_planners/runs/config.py`: the restrictions at L84-89, L121-132 and L201-203 accept the Nemotron profile.
  - `src/dllm_planners/bench/plan.py`: a `FALLBACK_S_PER_SAMPLE` entry, marked hypothesis.
  - `src/dllm_planners/speed/cost.py`: `DLLM_KV_POLICIES["nemotron-labs-diffusion-3b"]`, with the KV of the prefix and committed blocks kept and the 32-position block recomputed each step.
  - `src/dllm_planners/speed/arch.py`: a parser for `model_type: nemotron_labs_diffusion`, using the config values in Global Constraints.
- Test: `tests/unit/test_spec_nemotron.py`, `tests/integration/test_bench_nemotron_stub.py`.

**Interfaces:** Consumes Tasks 1-4. Produces specs that run end to end on the stub through `bench.py plan|run|score|aggregate`.

- [ ] **Step 1: Failing tests.**
  - `bench.py plan` accepts a spec with `model: nemotron-labs-diffusion-3b`, `rate: {kind: threshold-prefix, tau: [1.0, 0.9], engine: batched, batch: [32]}` and `rate: {kind: topk, k: [2, 4], engine: batched, batch: [32]}`, and the AR key with `{kind: autoregressive, engine: batched, batch: [32]}`.
  - A stub run writes `runs/<id>/` with a manifest carrying the revision, `PAD_ID` and the attention implementation name.
- [ ] **Step 2: Run them to verify they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them to verify they pass.**
- [ ] **Step 5: Commit.** `feat(bench): run Nemotron cells (batched diffusion and AR) through bench.py; KV policy and FLOP parser`

---

### Task 6: MGSM in 11 languages (`mgsm11-cot-0shot`)

**Files:**
- Modify: `src/dllm_planners/data/benchmarks.py`, `scripts/build_benchmarks.py`.
- Test: `tests/unit/test_benchmark_datasets.py`, `tests/integration/test_benchmark_datasets_files.py`.
- Output: `datasets/mgsm11-cot-0shot-v1{,-main,-pilot}.jsonl` and `.meta.json`.

**Interfaces:**
- Produces: `MGSM11_LANGS = ("bn", "de", "en", "es", "fr", "ja", "ru", "sw", "te", "th", "zh")`, `build_mgsm11(shots: int = 0)`, and the dataset name `mgsm11-cot-0shot`.
- Items keep today's format: `id mgsm-<lang>-NNNN`, `pair mgsm-NNNN`, `task mgsm_native_cot_<lang>`, `tags (lang,)`.
- `check_paired`, `pair_order`, `split_files`, `write_benchmark` take the language tuple as a parameter. The global `LANGS = ("en", "es")` stays for IFEval and FLORES.

- [ ] **Step 1: Failing tests:**

```python
def test_mgsm11_has_every_language_for_every_pair(): ...      # 250 pairs x 11 languages
def test_mgsm11_main_pairs_equal_mgsm_main_pairs():
    assert pairs("mgsm11-cot-0shot-v1-main") == pairs("mgsm-cot-0shot-v1-main")  # 200
def test_mgsm11_es_en_text_identical_to_mgsm():               # same rendered prompt and answer
    ...
def test_existing_dataset_hashes_unchanged(): ...             # build --check on the old names
```

- [ ] **Step 2: Run them to verify they fail.**
- [ ] **Step 3: Implement.** The `juletxara/mgsm` parquet for the 9 new languages is a small download.
- [ ] **Step 4: Build and check.**
  - Run `uv run python scripts/build_benchmarks.py build mgsm11-cot-0shot` and then `... build --check`. Expected: the new files are written and the old hashes are unchanged.
  - Run `uv run python scripts/build_benchmarks.py lengths mgsm11-cot-0shot --json <tmp>` and record the longest prompt per language in the commit message.
- [ ] **Step 5: Commit** (the data files are small, about 1 MB). `feat(data): MGSM in 11 languages (mgsm11-cot-0shot), same pairs and split as mgsm-cot-0shot`

---

### Task 7: `broken_words@2` in de, fr, ru, bn, sw, te

**Files:**
- Modify:
  - `src/dllm_planners/metrics/hunspell.py`: `LANG_DICTS` for `de` (folder `de`, the `de_DE_frami` dictionary), `fr_FR`, `ru_RU`, `bn_BD`, `sw_TZ`, `te_IN`, all at `DICT_COMMIT 4f1df64b…`, plus their `SHA256` entries.
  - `src/dllm_planners/metrics/broken_words_v2.py`, `src/dllm_planners/metrics/words.py`, `scripts/fetch_dictionaries.py`, `src/dllm_planners/analysis/broken_words_v2.py` (`LANG_NAMES`).
- Test: `tests/unit/test_broken_words_v2.py`, `tests/unit/test_hunspell.py`, new `tests/unit/test_broken_words_multilang.py`.

**Interfaces:**
- Produces: `SUPPORTED_LANGS = ("es", "en", "de", "fr", "ru", "bn", "sw", "te")` and `UNSUPPORTED_LANGS = ("ja", "zh", "th")`, which raise `ValueError` with the reason "no whitespace word boundaries".
- Per-language rules:
  - `other_script` takes an allowed script per language (Latin for es, en, de, fr, sw; Cyrillic for ru; Bengali for bn; Telugu for te).
  - The `proper_noun` skip is disabled for `de`, because German capitalises all nouns.
  - The foreign partner is English for every non-English language, and Spanish for English (unchanged).
  - wordfreq Zipf is used only where wordfreq has the language (bn, de, fr, ru). sw and te use Hunspell only. Record this as a known weakness in the module doc.
- `DETECTOR` stays `det2` and es/en behaviour is unchanged.

- [ ] **Step 1: Failing tests.**
  - Per language: a correct sentence gives 0 broken words.
  - A planted truncation is detected, using example strings written in the test: «Haus» → «Hau» in de, «maison» → «mais» + «on» splice in fr, «дом» truncated in ru, one Bengali and one Telugu word.
  - `ja`, `zh` and `th` raise.
  - The existing es/en tests pass unchanged. The old test expecting `"fr"` to raise is replaced by one expecting `"ja"` to raise.
- [ ] **Step 2: Run them to verify they fail.** Run `uv run pytest tests/unit/test_broken_words_multilang.py tests/unit/test_broken_words_v2.py tests/unit/test_hunspell.py -v`.
- [ ] **Step 3: Implement.** Fetch the new dictionaries with `uv run python scripts/fetch_dictionaries.py --lang de` (and the others), and pin their sha256.
- [ ] **Step 4: Run them to verify they pass**, plus `uv run pytest tests/integration/test_score_v2.py -v`.
- [ ] **Step 5: Commit.** `feat(metrics): broken_words@2 in de, fr, ru, bn, sw, te (script-aware, unvalidated); refuse ja, zh, th`

---

### Task 8: Per-language token cost

**Files:**
- Create: `src/dllm_planners/tokenization/token_cost.py`, `scripts/token_cost.py`, `tests/unit/test_token_cost.py`.

**Interfaces:**
- Produces: `token_cost_table(questions: Mapping[str, Mapping[str, str]], tokenizers: Mapping[str, TokenizerSpec], *, ref_lang: str = "en", n_resamples: int = 2000, seed: int = 0) -> list[dict]`.
  - `questions[lang][pair]` is the raw MGSM `question` column, not the lm-eval prompt.
  - For each (tokenizer, lang) row: the mean over pairs of tokens(lang) / tokens(en), a bootstrap CI95 over pairs, and the median.
- CLI: `uv run python scripts/token_cost.py --out-dir DIR`. It reads `juletxara/mgsm` @ `b2f13d426afe3be8d69a7e739b36724db8b66bbc` for the 11 languages. Tokenizers: `qwen2.5` (from `fast-dllm-v2-7b`) and `nemotron` (from `nemotron-labs-diffusion-3b`). It writes `token_cost.csv` and `.md`.

- [ ] **Step 1: Failing test.** With a fake tokenizer that splits on characters, a pair with an English question of 10 characters and a German one of 15 gives ratio 1.5, and `en` gives 1.0.
- [ ] **Step 2: Run it to verify it fails.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run it to verify it passes,** then run the CLI. The first numbers go in the commit message as a smoke.
- [ ] **Step 5: Commit.** `feat(tokenization): per-language token cost on parallel MGSM questions`

---

### Task 9: Extractor evaluation tooling (design §6, E1)

**Files:**
- Create: `src/dllm_planners/scoring/extractors.py`, `scripts/extractor_eval.py`, `tests/unit/test_extractors.py`.

**Interfaces:**
- Produces:
  - `lenient_answer(text: str) -> float | None`: the issue #30 rule, the last `\boxed{...}` or else the last number.
  - `final_answer(text: str) -> float | None`: the last `\boxed{...}`; else, in the last sentence that contains a number, a `**bold**` number, else the number after the last `=`, else the first number.
  - Both functions strip the stop token.
- CLI:
  - `export --cells RUN_DIR... --n-per-cell 60 --seed 0 --out-dir DIR`: a blinded sheet (item id, the output tail of up to 400 characters, an empty `human_answer` column) and a key file. Never share the key.
  - `score --sheet FILE --key FILE`: the error rate per extractor (official `quality_primary`, lenient, final) against `human_answer`, per cell and language, with Wilson CI95.

- [ ] **Step 1: Failing tests**, with the strings observed in the 2026-11-25 smoke as fixtures:
  - `"So, Kylar needs to pay **$64** for 16 glasses."` → final 64 and lenient 16.
  - `"\\(\\boxed{12}\\)."` → both 12.
  - `"80 - 60 = 20\n\n¡Que tengas un gran día!"` → final 20.
  - `"John is 45 miles from home at the end of those 4 hours."` → final 45.
- [ ] **Step 2: Run them to verify they fail.**
- [ ] **Step 3: Implement.** Write the regexes in raw strings with the Write tool, not with shell heredocs (a heredoc collapsed `\\` in the 2026-11-25 smoke).
- [ ] **Step 4: Run them to verify they pass**, then export one sheet for Qwen and Fast-dLLM v2 PARD, es/en, from the checkpoint 3 and 4 runs.
- [ ] **Step 5: Commit.** `feat(scoring): answer extractors and a blinded extractor-evaluation sheet`

**Human step after Task 9:** Ciro or a teammate fills `human_answer`. Then `score` picks the extractor, preferring compatibility with experiment 1. The choice goes into the design note before Task 11's specs are frozen.

---

### Task 10: GPU parity, padding and smoke suite (VM; agent-run with Ciro's OK)

**Files:**
- Create: `tests/gpu/test_nemotron_gpu.py`, `scripts/nemotron_smoke.py`.
- Modify: `specs/comparison_experiment/worker/job.sh` `CMD_ALLOW_RE`, only if the worker must run these (Task 11 decides).

**Interfaces:**
- Consumes Tasks 1-5.
- Produces: `uv run pytest -m gpu tests/gpu/test_nemotron_gpu.py` and `uv run python scripts/nemotron_smoke.py --out-dir results/nemotron/smoke`. The smoke writes `report.md` + `report.json`:
  - parity at B = 1: our diffusion loop vs `generate(block_length=32, threshold=0.9)` with a native-rule test planner, and our AR vs `ar_generate`. Token identity up to the first EOS, on 32 MGSM prompts (16 es, 16 en);
  - artificial padding: the max |Δlogit| at the real positions, bf16;
  - padded vs length-bucketed at the same B, against B = 1: per-row token identity and first-divergence position, on 64 prompts (the `batch_agreement.py` logic);
  - quality: padded at the largest B that fits vs B = 1, on 100 MGSM items per language (es, en), with the paired score difference and CI95;
  - memory and seconds per sample at B in {16, 32, 64} with 512 new tokens;
  - saturation: about 50 items per cell, AR and `topk` k 2, MGSM es, en and sw, and FLORES+ es and en.
- Decision rule (from the design): if the artificial-padding test fails, or padded is worse than bucketed in token identity against B = 1, the specs use `bucket_by_length`.

- [ ] **Step 1:** Write the GPU tests and the smoke script. They are marked `gpu` and skipped by default.
- [ ] **Step 2:** Check on CPU with the stub that the script runs end to end and writes both report files: `uv run python scripts/nemotron_smoke.py --stub --out-dir <tmp>`.
- [ ] **Step 3: Commit.** `test(gpu): Nemotron parity, padding and smoke suite; smoke report script`
- [ ] **Step 4 (VM, after Ciro's OK to download 7.76 GB and use the GPU):** run both, commit `results/nemotron/smoke/`, and record in the design note which batching mode and B the specs use.

---

### Task 11: Experiment specs and worker material

**Files:**
- Create:
  - `configs/experiments/nemo-a-mgsm.yaml` and `nemo-a-flores.yaml`: Nemotron dLLM key with `threshold-prefix` tau [1.0, 0.9] and `topk` k [2, 4], plus the AR key; es/en; the existing `-main` datasets.
  - `configs/experiments/nemo-b-mgsm11.yaml`: AR key + `threshold-prefix` tau [0.9]. Only the 9 new languages; es/en come from A.
  - `configs/experiments/nemo-b-mgsm11-l2r.yaml`: `threshold-prefix` tau [1.0], conditional.
  - A preregistration, `specs/<experiment dir>/preregistration.md`. It copies the design's predictions P1-P5, the decision rule for the L2R condition, the metrics, the extractor chosen in Task 9, and the batching mode chosen in Task 10.
- Worker material: **blocked on Ciro's decision W** (checkpoint 5 of experiment 1, or a new experiment with the same rules). Both variants:
  - **W = new experiment:**
    - Parametrize `specs/comparison_experiment/worker/run.sh` and `job.sh` with an experiment root (results root, prompt file, checkpoint list, parity command, allowlist) instead of copying them.
    - Add `specs/nemotron_experiment/worker/prompt.md`, with checkpoint 1 = A and checkpoint 2 = B, and the rules sections copied verbatim from `prompt-final.md` (statistics, output contract, HUMAN_APPROVED, cost accounting).
    - Results go under `results/nemotron/checkpoint-N/`.
    - Update `tests/unit/test_worker_scripts.py`.
  - **W = checkpoint 5:**
    - Extend the checkpoint loop (`run.sh` L44-47) and the case (`job.sh` L40) to 5, and add a cap row and a checkpoint 5 section to `prompt-final.md`.
    - Note: experiment 1's FDv2-specific sections (models, data, global batch) would need explicit exceptions for checkpoint 5.
    - Update the pinned tests.
- Checks: `uv run python scripts/bench.py plan configs/experiments/nemo-*.yaml --check-prompts` passes for every spec, and the hour estimate is recorded in the preregistration.
- Commit: `docs(spec): Nemotron experiment specs and preregistration; worker material`

---

### Task 12: Report tables and plots

**Files:**
- Create: `scripts/nemotron_report.py`, `src/dllm_planners/analysis/nemotron.py`, `tests/unit/test_nemotron_report.py`.

**Interfaces:**
- Consumes: `results/<exp>/items.csv` (from `bench.py rows`), the token-cost CSV (Task 8), and the Fast-dLLM v2 and Qwen reference cells already in `results/cp1-*`, `cp3-*` and `cp4-*`.
- Produces: `uv run python scripts/nemotron_report.py --out-dir results/nemotron/report`, which writes the tables and figures in the design (§7). Every value is raw per cell with a CI95; differences appear only in T6.
  - Tables T1-T6.
  - Figures A1 (es/en scores per cell, in the experiment 1 teaser style), A2 (score vs forwards per token), A3 (word breaks per decoder, Nemotron vs Fast-dLLM v2), B1 (MGSM per language ordered by data tier, Nemotron AR and PARD, with the Fast-dLLM v2 and Qwen es/en marks), B2 (PARD word breaks in the 8 supported languages) and B3 (PARD tokens per forward vs token cost).
- Data tiers are fixed in the module: tier 2 = de, es, fr, ja, zh; tier 1 = ru, th; tier 0 = bn, sw, te; en = reference.

- [ ] **Step 1: Failing test.** On a synthetic `items.csv` with 2 languages × 2 decoders, T1 has one row per cell with its CI, T6 holds paired differences, and the figures are written as files.
- [ ] **Step 2: Run it to verify it fails.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run it to verify it passes.**
- [ ] **Step 5: Commit.** `feat(analysis): Nemotron experiment tables and figures`

---

### After the tasks (lead, then humans)

1. The lead runs `uv run pytest` and `uv run ruff check .` once, then the whole-branch review.
2. Documentation:
   - `ARCHITECTURE.md`: the Nemotron adapter, the left-padded batched path and the registry contract change.
   - `AGENTS.md` command list: `token_cost.py`, `extractor_eval.py`, `nemotron_smoke.py`, `nemotron_report.py`, `build_benchmarks.py build mgsm11-cot-0shot`.
   - A model note `vault/10-research/models/nemotron-labs-diffusion-3b.md` (type `model`).
3. Open the PR, which includes a registry contract change. It gets one human review.
4. On the VM, with Ciro's OK: Task 10 step 4, then the human approval of the smoke, then the worker runs A (checkpoint 1), human approval, then B (checkpoint 2), with L2R in B only if A meets the condition.
