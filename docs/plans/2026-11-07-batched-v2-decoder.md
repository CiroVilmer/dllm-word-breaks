# Batched Fast-dLLM v2 Decoder Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Decode Fast-dLLM v2 7B in batches of 16 or 8 with the sub-block cache, write one trace v0 sample per row through the bench, time it against HF `generate` under one comparability contract, and measure batch-vs-batch-1 agreement for both sides.

**Architecture:** A second loop, `decoding/batch_loop.py`, owns the batched forwards and every counter. It ports the official `batch_sample` schedule: right-padding with `mask_id`, a batch-wide block refresh, a sub-block exit when the whole batch is done, block commits. Only the selection step changes. There is a vectorized threshold path (copied from the official code, the only timed path) and a per-row path that calls `Planner.select` for any count rule. Finished rows are `keep` (inert until the batch ends, like HF) or `drop` (removed at the block end, like the official code). The bench gets `engine: batched`, mirroring #21's `engine: hf-generate`. `decode()` and the batch-1 adapter do not change.

**Tech Stack:** Python, PyTorch (SDPA), transformers 4.57.6 (pinned in `uv.lock`), pytest, ruff. No new dependency.

**Spec:** `vault/10-research/investigations/2026-11-07-batched-dllm-decoding.md` holds the decisions and the confirmed choices of 2026-11-07. Context: `vault/10-research/investigations/2026-11-07-harness-gaps-final-spec.md` (task T4, parts of T7) and `specs/comparison_experiment/worker/prompt-final.md` ("Models and execution", "Checkpoint 0" steps 1–3, tables 40 and 43). The official code is NVlabs/Fast-dLLM `v2/generation_functions.py` @ `a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b` ("gf" below). The HF modeling is `Efficient-Large-Model/Fast_dLLM_v2_7B` @ `0661abf5f9f0ee338970d091052a26c8efa51974` ("mod" below).

## Global Constraints

- Branch `cv/feat-batched-v2` from `main`. Open a PR with one human review: it changes shared contracts (the trace schema, the bench spec format, an `ARCHITECTURE.md` invariant). Conventional Commits. No AI co-author trailer.
- Block 32, sub-block 8, greedy, stop id 151645 (`<|im_end|>`), mask id from the registry (151665).
- `decode()`, `FastDLLMv2Adapter` and every existing test stay unchanged. The batch-1 path must stay bit-stable.
- Count forwards inside `batch_loop.py`, never by formula (AGENTS.md).
- Planner names follow ADR-0001. Grouping rules other than `co-reveal` are out of scope (a later plan). The per-row path must accept any `Planner`.
- The trace schema change is additive only: new optional fields, `schema_version` unchanged. After the change, run `uv run python scripts/export_openapi.py` and `pnpm --dir web gen:types`.
- The official oracle is copied verbatim with the Apache-2.0 notice. Allowed patches: (1) `past_key_values.batch_select_indices(~finished_flag)` replaces gf:153-155, because transformers 4.57.6 has no `key_cache`; (2) `tokenizer.pad_token_id` comes in as an argument. Each patch is marked `# PATCH:` with its reason.
- GPU tests are written, marked `@pytest.mark.gpu`, and never run by the agent (human-run, AGENTS.md).
- Claims in docstrings and docs are labelled measured / sourced / hypothesis.

### Definitions pinned by this plan (from the spec note)

- **Forward kinds:** `prefill` (shared prefix, gf:36-37), `full` (32-token block forward, refresh, gf:103), `partial` (8-token sub-block forward with `replace_position`, gf:108), `commit` (gf:81).
- **Per-row counters**, recorded in the loop:
  - `batch_fwd`: every forward of the batch call.
  - `row_present_fwd`: forwards in which the row was in the batch tensor. Under `keep` this equals `batch_fwd`.
  - `row_active_fwd`: decode forwards (`full` or `partial`) in which the row had at least one mask in the active sub-block. This is the spec's definition.
  - `row_full_fwd` / `row_partial_fwd`: split of `row_active_fwd` by kind.
- **Per-row `nfe_by_role`** in `Totals`, so that existing metrics (forwards per word) keep working:
  - `prefill`: forwards before the row's first generation block that processed its prompt.
  - `decode`: `row_active_fwd`.
  - `commit`: commits of the row's generation blocks before it finished.
  - Inactive or inert forwards count only in `row_present_fwd` and `batch_fwd`. `nfe_total` is the sum of the three roles. At B = 1 the tokens equal what `decode()` gives for the same row. `nfe_total` is equal only when the row stops by length: `decode()` stops inside a block once the stop token has no mask before it (`loop.py`, `stop.settled`), and the official schedule finishes the block (gf:74-79). The difference is recorded, not hidden (tested in Task 4).
- **`keep` mode:** when a row finishes (its stop token is revealed and no mask lies before it in its region), its later slots are filled with the tokenizer pad id instead of `mask_id`. It then has no mask, so it never triggers the refresh (gf:102) and never holds back the sub-block exit (gf:98).
- **Output of a row:** cut after the first stop id, and at `max_new_tokens` counted from that row's own prompt length.

## Review Focus

1. **A mixed batch with prompt lengths ≤ 32, exactly 32·m, and 32·m + r.** The no-prefill quirk and the prefill-argmax rows (gf:36-46) must match the oracle. Test in Task 3.
2. **Every row finishes inside the first block while `min_len ≤ 32`.** The official code would call `batch_select_indices` on a `None` cache. The loop must return all rows, not crash. Test in Task 3.
3. **One row reaches `max_new_tokens` while the others stopped early (`keep`).** That row is cut at its own cap, and the others' outputs equal `drop` mode. Test in Task 4.
4. **The last canonical batch is shorter than B.** It runs at its real size, is recorded as such in the manifest, and is never padded with duplicated items. Test in Task 6.
5. **A crash in the middle of a batch, then a resume.** Nothing of an unfinished batch is written. The resume regenerates the whole batch. Rows already on disk whose regenerated output differs are recorded in `regen_mismatch.jsonl`, as #21 does. Test in Task 6.

---

### Task 1: Batch stub model with block cache, and the verbatim official oracle

**Files:**
- Create: `tests/support/stub_v2_batch.py`
- Create: `tests/support/official_v2_batch.py`
- Test: `tests/oracle/test_official_v2_batch_oracle.py`

**Interfaces:**
- Produces: `StubV2BatchModel(vocab=64, mask_id=63, stop_id=62, pad_id=61, dtype=torch.float32, seed=0, stop_rate=0.0)` with `.forward(input_ids, use_cache, past_key_values, update_past_key_values, block_size, use_block_cache, block_past_key_values, replace_position, logits_to_keep=0)`. It returns `SimpleNamespace(logits [B, Q, V], past_key_values, block_past_key_values)` and counts calls by kind in `.calls: collections.Counter` (`prefill`, `full`, `partial`, `commit`).
  - `StubBatchCache` (prefix cache) keeps per-row token lists. It supports `get_seq_length()`, `batch_select_indices(mask_or_idx)` and `__len__`.
  - `StubBlockCache` keeps a per-row snapshot of the 32 block tokens. `replace_position` overwrites `[rp, rp+8)` in place.
- Produces: `official_batch_sample(model, input_ids, seq_len, min_len, *, mask_id, stop_token, pad_token_id, max_new_tokens, block_size=32, small_block_size=8, threshold, use_block_cache) -> dict[int, torch.Tensor]`, a verbatim copy of gf:17-168.

- [ ] **Step 1: Write the failing tests.**

```python
def test_stub_partial_forward_sees_stale_block_snapshot():
    # full forward stores block tokens; a partial forward replaces [8:16) only;
    # the logits of the partial forward depend on the snapshot of [16:32) taken at the full forward,
    # not on the current tokens there
def test_stub_rows_are_independent():
    # logits of row r are identical whether r is alone or in a batch of 3 (stub has no numerics coupling)
def test_stub_batch_select_indices_drops_rows():
def test_oracle_runs_on_stub_mixed_lengths():
    # prompt lengths [5, 32, 40, 64, 70], threshold 0.9, use_block_cache True and False:
    # returns one tensor per original index; each row's tokens after its first stop are pad
def test_oracle_patch_markers_present():
    # source of official_v2_batch.py contains exactly two '# PATCH:' lines and the Apache-2.0 notice
```

- [ ] **Step 2: Run them and confirm they fail.** `uv run pytest tests/oracle/test_official_v2_batch_oracle.py -v` should fail with ImportError.
- [ ] **Step 3: Implement the stub and the oracle.**
  - Stub logits: a hash of (row prefix tokens, block snapshot tokens with the fed tokens written over them, fed ids, j, seed), as in `stub_v2_model.py` `_row`.
  - `logits_to_keep=1` returns only the last position.
  - The oracle body is gf:17-168, unchanged except for the two `# PATCH:` lines. `sample_with_top_p` at `temperature=0` is argmax with the probability of that argmax (gf:113-114).
- [ ] **Step 4: Run the tests and confirm they pass.** Same command, expect PASS. Then run `uv run ruff check tests/support tests/oracle`.
- [ ] **Step 5: Commit.** `test: batch stub with block cache and the verbatim official batch_sample oracle`

### Task 2: Batched adapter primitives

**Files:**
- Create: `src/dllm_planners/models/fast_dllm_v2_batch.py`
- Test: `tests/unit/test_fast_dllm_v2_batch_adapter.py`

**Interfaces:**
- Consumes: the Task 1 stub. `BLOCK`, `STOP_TOKEN_ID` and `load_fast_dllm_v2` from `models/fast_dllm_v2.py` (reused, not copied).
- Produces: `FastDLLMv2BatchAdapter(model, *, mask_id=151665, stop_id=151645, pad_id: int, small_block=8, block_cache: bool = True, suppress_stop: bool = False)` with:
  - `prefill(input_ids: Tensor[B, P]) -> tuple[cache | None, Tensor[B] | None]`. It runs on the prefix `[:, :min_len//32*32]` with `logits_to_keep=1` and returns the cache and the last-logit argmax.
  - `forward_full(x_block: Tensor[B, 32], cache) -> tuple[Tensor[B, 32, V], block_cache]`. The logits are already shifted (`cat([l[:, :1], l[:, :-1]])`, gf:111).
  - `forward_partial(x_sub: Tensor[B, 8], cache, block_cache, replace_position: int) -> Tensor[B, 8, V]`. Shifted per gf:108-112.
  - `commit(x_block: Tensor[B, 32], cache) -> tuple[cache, Tensor[B]]`. Runs `update_past_key_values=True` and returns the next-token argmax (gf:81-83).
  - `select_rows(cache, keep: Tensor[B] bool) -> cache`. Calls `batch_select_indices`.
  - With `suppress_stop=True`, the stop logit is `-inf` in every returned logit tensor (used for the memory check only).
  - `.spec: ModelSpec` with `name="fast-dllm-v2"`.
- Produces: `load_fast_dllm_v2_batch(entry, dtype, *, device="cuda", **kw) -> tuple[FastDLLMv2BatchAdapter, tokenizer]`. It reuses the id checks of `load_fast_dllm_v2` and takes `pad_id` from `tokenizer.pad_token_id`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_forward_full_shifts_logits(): ...       # new[:,0]==raw[:,0], new[:,j]==raw[:,j-1]
def test_forward_partial_writes_block_cache_in_place(): ...
def test_prefill_uses_logits_to_keep_one(): ...  # stub records logits_to_keep==1
def test_prefill_none_when_min_len_le_block(): ...
def test_suppress_stop_masks_stop_logit(): ...
def test_select_rows_keeps_order(): ...
```

- [ ] **Step 2: Run them and confirm they fail.** `uv run pytest tests/unit/test_fast_dllm_v2_batch_adapter.py -v`
- [ ] **Step 3: Implement** the adapter in `fast_dllm_v2_batch.py`, with the module docstring citing gf and mod lines.
- [ ] **Step 4: Run the tests and confirm they pass**, then run ruff.
- [ ] **Step 5: Commit.** `feat(models): batched Fast-dLLM v2 adapter primitives with sub-block cache`

### Task 3: Batch loop with the official schedule and vectorized threshold (check a)

**Files:**
- Create: `src/dllm_planners/decoding/batch_loop.py`
- Create: `src/dllm_planners/decoding/batch_records.py`
- Modify: `ARCHITECTURE.md` (codemap `decoding/`; the invariant "One loop owns the forward pass…" becomes "Each execution mode has one loop that owns its forwards and counters: `decode()` at batch 1, `decode_batch()` for batched block diffusion; nothing else calls the model.")
- Test: `tests/oracle/test_batch_loop_vs_official.py`
- Test (GPU, human-run): `tests/gpu/test_batch_v2_gpu.py`

**Interfaces:**
- Consumes: `FastDLLMv2BatchAdapter` (Task 2).
- Produces, in `batch_records.py`:
  - `RowStats(batch_fwd: int, row_present_fwd: int, row_active_fwd: int, row_full_fwd: int, row_partial_fwd: int, nfe_by_role: dict[str, int])`.
  - `BatchDecodeResult(rows: tuple[DecodeResult, ...], stats: tuple[RowStats, ...], batch_fwd: int, wall_s: float, finished_rows: str, batch_size: int)`. Rows come in input order. Each `DecodeResult` holds that row's prompt, output (cut per row) and `steps`. Steps are filled only in `selection="planner"` mode; the vectorized path leaves `steps=()`.
- Produces, in `batch_loop.py`: `decode_batch(adapter, prompts: Sequence[Tensor], max_new_tokens: int, *, selection: Literal["threshold", "planner"], tau: float | None = None, planner: Planner | None = None, finished_rows: Literal["keep", "drop"] = "keep", record_steps: bool = True) -> BatchDecodeResult`.
  - Right-pad with `mask_id` (gf caller, `v2/eval.py` L228-246).
  - `seq_len` and `min_len` are computed inside.
  - The global `num_blocks` comes from gf:33.
  - The block cache is used only when `adapter.block_cache` is set.

- [ ] **Step 1: Write the failing tests** (check a). Run the oracle and the loop with `selection="threshold"`, `tau=0.9`, `finished_rows="drop"` on the same stub.

```python
@pytest.mark.parametrize("lens", [[40], [5], [32], [64], [5, 32, 40, 64, 70], [33, 33, 33]])
@pytest.mark.parametrize("block_cache", [True, False])
@pytest.mark.parametrize("stop_rate", [0.0, 0.3])
def test_threshold_drop_matches_official_tokens(lens, block_cache, stop_rate):
    # per original row: loop output ids == oracle output cut after first stop and at max_new_tokens
def test_forward_count_matches_stub_calls():
    # batch_fwd == sum(stub.calls.values()); full/partial split == stub.calls['full'], ['partial']
def test_all_rows_finish_in_first_block_no_crash():   # Review Focus 2: lens [3, 4], stop_rate 1.0
def test_row_active_fwd_bruteforce():
    # recompute from a recorded per-forward mask snapshot: count forwards where row had a mask in
    # the active sub-block; equals stats.row_active_fwd for every row
```

- [ ] **Step 2: Run them and confirm they fail.** `uv run pytest tests/oracle/test_batch_loop_vs_official.py -v`
- [ ] **Step 3: Implement `decode_batch`.**
  - Same control flow as gf:33-168, in this order: prefill, block loop, sub-block loop, refresh condition (`.any()` gf:102), selection, finished flags, commit, removal under `drop`.
  - Counters are device tensors incremented per forward, with one host copy at the end.
  - The vectorized selection is gf:116-123 verbatim.
  - The planner selection is a `NotImplementedError` stub until Task 4.
- [ ] **Step 4: Write the GPU test, but do not run it.** `test_batch_threshold_matches_official_gpu`: real `fast-dllm-v2-7b`, bf16, 4 MGSM prompts of mixed length, `drop`. Loop tokens must equal oracle tokens. Mark it `@pytest.mark.gpu`.
- [ ] **Step 5: Run the CPU tests and confirm they pass**, then run `uv run pytest -q` (the whole suite stays green) and ruff.
- [ ] **Step 6: Commit.** `feat(decoding): batched loop for Fast-dLLM v2 with the official schedule and sub-block cache`

### Task 4: Per-row planner path, `keep` mode, check b, and the B = 1 identity

**Files:**
- Modify: `src/dllm_planners/decoding/batch_loop.py`
- Test: `tests/integration/test_batch_loop_planner.py`

**Interfaces:**
- Consumes: `Planner.select(view, state)`, `StepView`, `DecodeState`, `StepRecord`, `build_planner`.
- Produces: in `selection="planner"` mode, `decode_batch` builds one `StepView` per active row from that row's sub-block logits. Candidates are the row's masked positions in the active sub-block, ascending, with absolute positions in the row's own canvas. `cost` is a `ForwardCost` of that forward. A row without candidates is skipped and counts no active forward. The loop calls `planner.select(view, row_state)` and checks the selection as `loop.py:212-225` does (non-empty unless the rule allows it, no duplicates, subset of candidates). It appends a `StepRecord` whose `fwd` is the batch forward index.
- Produces: `keep` mode as defined under "Definitions pinned by this plan".

- [ ] **Step 1: Write the failing tests.**

```python
def test_planner_threshold_equals_vectorized():      # same tokens and RowStats, B=4 mixed lengths
def test_keep_equals_drop_tokens():                   # every row, threshold and top-k k=2, stop_rate 0.3
def test_keep_row_present_equals_batch_fwd():
def test_row_hits_cap_while_others_stopped():         # Review Focus 3
def test_b1_no_cache_topk_matches_decode(k):          # check b: k in 1,2,4,8, stop_rate 0.3; output tokens equal decode()
def test_b1_nfe_matches_decode_when_no_stop():          # stop_rate 0: nfe_by_role equals decode() for top-k and threshold
def test_b1_nfe_exceeds_decode_by_block_tail_on_stop(): # stop_rate 1.0: extra decode forwards == forwards spent after the stop inside its block
def test_topk_at_subblock_tail_reveals_min_k_remaining():
def test_step_records_use_batch_forward_index():
```

- [ ] **Step 2: Run them and confirm they fail.** `uv run pytest tests/integration/test_batch_loop_planner.py -v`
- [ ] **Step 3: Implement the per-row path and `keep`.**
  - The per-row `StepView` fields mirror `FastDLLMv2Adapter.forward_window`: argmax `tok`, `conf` in the softmax dtype, `entropy`, `top_ids`/`top_p` with K = 5.
  - Under `keep`, a finished row gets pad written into its remaining slots of the current and later blocks at the moment it finishes.
- [ ] **Step 4: Run the tests and confirm they pass.** Then run the full suite and ruff.
- [ ] **Step 5: Commit.** `feat(decoding): per-row planner selection and keep mode in the batched loop`

### Task 5: Trace output for batched rows (additive schema)

**Files:**
- Modify: `src/dllm_planners/trace/schema.py` (new `BatchStats` model; `Totals.batch: BatchStats | None = None`)
- Modify: `src/dllm_planners/trace/sample.py` (`build_result(..., batch: RowStats | None = None, batch_meta: dict | None = None)`)
- Modify: `web/openapi.json` and the web types (regenerated)
- Test: `tests/unit/test_trace_batch_fields.py`, plus the existing schema drift test

**Interfaces:**
- Produces: `BatchStats(batch_size: int, batch_index: int, slot: int, finished_rows: str, batch_fwd: int, row_present_fwd: int, row_active_fwd: int, row_full_fwd: int, row_partial_fwd: int)`. All fields are required inside the optional block.
- In a batched sample, `TokenRow.reveal_fwd` is the batch forward index. `Totals.nfe_*` come from `RowStats.nfe_by_role`. `Totals.wall_s` is the batch wall time divided by the batch's real size (the same convention as `replay_one`).

- [ ] **Step 1: Write the failing tests.**

```python
def test_totals_batch_optional_roundtrip():          # old result.json without `batch` still validates
def test_build_result_fills_batch_block():
def test_broken_words_v2_scores_batched_run(tmp_path):
    # write a batched row via RunWriter, then metrics.broken_words_v2.score_run(run_dir, lang="es") returns rows
```

- [ ] **Step 2: Run them and confirm they fail.** `uv run pytest tests/unit/test_trace_batch_fields.py -v`
- [ ] **Step 3: Implement the change.** Then run `uv run python scripts/export_openapi.py` and `pnpm --dir web gen:types`.
- [ ] **Step 4: Run the tests and confirm they pass:** `uv run pytest -q`, `pnpm --dir web test`, ruff.
- [ ] **Step 5: Commit.** `feat(trace): optional per-row batch stats in Totals (additive)`

### Task 6: Bench engine `batched`

**Files:**
- Modify: `src/dllm_planners/runs/config.py` (`ENGINE_BATCHED = "batched"`; `RunConfig.batch: int | None`, `RunConfig.finished_rows: str = "keep"`)
- Modify: `src/dllm_planners/bench/spec.py` (rate kinds `threshold` and `topk` accept `engine: batched`, `batch: [B, ...]`, `finished_rows: keep|drop`; one cell per batch size; slug `<rate-slug>-b<B>`, plus `-drop` for drop)
- Modify: `src/dllm_planners/bench/plan.py` (reject `engine: batched` on any model whose profile is not Fast-dLLM v2; print the batch on each row)
- Modify: `src/dllm_planners/bench/execute.py` (`_run_batched_cell`, modelled on `_run_generate_cell`: `canonical_batches`, `session_batches`, OOM record, `--max-hours`, `regen_mismatch.jsonl`, manifest `regime.engine = {name: batched, batches, finished_rows, block_cache: true, small_block: 8}`)
- Modify: `ARCHITECTURE.md` (the `bench/` bullet), `AGENTS.md` (command comment), `tests/README.md`
- Test: `tests/integration/test_bench_batched.py`

**Interfaces:**
- Consumes: `decode_batch` (Tasks 3–4), `build_result(batch=…)` (Task 5), `RunWriter`, `canonical_batches`, `session_batches`, `_record_oom`, `_note_mismatch`.
- Produces: bench spec syntax, for example `rate: {kind: topk, k: [1, 2, 4, 8], engine: batched, batch: [16]}` and `rate: {kind: threshold, tau: [0.9], engine: batched, batch: [16], finished_rows: drop}`.

- [ ] **Step 1: Write the failing tests**, using the stub loader injected the way the existing bench integration tests do.

```python
def test_cell_ids_unchanged_without_engine():         # existing h001 and AR cell ids stay identical
def test_batched_slug_and_cell_per_batch():
def test_plan_rejects_batched_on_llada():
def test_last_short_batch_runs_real_size():           # Review Focus 4: 5 items, batch 2 -> sizes [2, 2, 1]
def test_resume_regenerates_whole_batch_and_records_mismatch():  # Review Focus 5
def test_rows_and_score_work_on_batched_cell():       # bench.py score + rows on the cell
```

- [ ] **Step 2: Run them and confirm they fail.** `uv run pytest tests/integration/test_bench_batched.py -v`
- [ ] **Step 3: Implement the engine.**
- [ ] **Step 4: Run the tests and confirm they pass**, plus the full suite and ruff.
- [ ] **Step 5: Commit.** `feat(bench): engine batched for Fast-dLLM v2 cells`

### Task 7: Timed path and memory check for the dLLM side

**Files:**
- Create: `src/dllm_planners/speed/dllm.py`
- Create: `scripts/speed_dllm.py`
- Modify: `AGENTS.md` (command line), `ARCHITECTURE.md` (`speed/` bullet)
- Test: `tests/integration/test_speed_dllm_cpu.py`

**Interfaces:**
- Consumes: `decode_batch(selection="threshold", record_steps=False)`, `canonical_batches`, the pure statistics in `speed/ar.py` (import them, do not copy).
- Produces: `run_speed_dllm(adapter, prompts: Mapping[str, Tensor], *, batch: int, max_new_tokens: int, tau: float, finished_rows: str, warmup: int, repeats: int, sync: Callable[[], None], clock: Callable[[], float]) -> dict`.
  - Output keys: `scope: "dllm-batched"`, `batches`, `per_batch: [{ids, wall_s, tokens, words, output_ids}]`, `tokens_per_s`, `words_per_s`, `tokens_per_forward`, `forwards_per_word`, `peak_allocated_gib`, `peak_reserved_gib`, `finished_rows`, `block_cache: true`.
  - `memory_check(adapter, prompts, *, batch=16, max_new_tokens=1280) -> dict` uses `suppress_stop=True` on the longest prompts and returns peak allocated and reserved memory, or `{"oom": true, ...}`.
- Timing protocol (contract item 6): `sync(); t0 = clock(); decode_batch(...); sync()` once per batch, with model load and warmup outside.

- [ ] **Step 1: Write the failing tests.**

```python
def test_one_sync_pair_per_batch(monkeypatch):        # spy on the injected sync: 2 calls per timed batch
def test_no_trace_records_in_timed_path():            # result rows have steps == ()
def test_output_ids_saved_per_row():                  # needed by check d
def test_tokens_counted_to_first_stop_inclusive():
def test_memory_check_reports_reserved_and_suppresses_stop():
```

- [ ] **Step 2: Run them and confirm they fail.** `uv run pytest tests/integration/test_speed_dllm_cpu.py -v`
- [ ] **Step 3: Implement.** The script writes `runs/speed/*.json` (gitignored) and mirrors `scripts/speed_ar.py` arguments: `--model --spec --limit --max-new-tokens --batch --tau --finished-rows --warmup --repeats --memory-check --out-dir`.
- [ ] **Step 4: Run the tests and confirm they pass**, plus the full suite and ruff.
- [ ] **Step 5: Commit.** `feat(speed): batched Fast-dLLM v2 timing and memory check`

### Task 8: AR side under the same contract

**Files:**
- Modify: `src/dllm_planners/speed/ar.py` (`_batches` → `canonical_batches` with no cycling; return per-request `output_ids`; `words`, `words_per_s`, `peak_reserved_gib`; `memory_check_ar(...)` with `min_new_tokens = max_new_tokens` on the longest prompts)
- Modify: `scripts/speed_ar.py` (`--memory-check`)
- Test: `tests/integration/test_speed_ar_cpu.py` (extend)

**Interfaces:**
- Produces: the same output keys as `run_speed_dllm` where they apply (`per_batch[].output_ids`, `words_per_s`, `peak_reserved_gib`), and `scope` stays `"ar-only"`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_batches_are_canonical_and_never_cycled():    # 5 prompts, batch 2 -> [2, 2, 1], no duplicate ids
def test_output_ids_returned_per_request():
def test_reserved_memory_reported():
def test_memory_check_forces_length():                # every row has exactly max_new_tokens new tokens
```

- [ ] **Step 2: Run them and confirm they fail.**
- [ ] **Step 3: Implement.** Remove `duplicated_prompts_in_batch` only if nothing else reads it (grep first).
- [ ] **Step 4: Run the tests and confirm they pass**, plus the full suite and ruff.
- [ ] **Step 5: Commit.** `fix(speed): AR timing uses canonical batches, keeps outputs, reports reserved memory`

### Task 9: Batch agreement for both sides (check d)

**Files:**
- Create: `src/dllm_planners/analysis/batch_agreement.py`
- Create: `scripts/batch_agreement.py`
- Modify: `AGENTS.md` (command line)
- Test: `tests/unit/test_batch_agreement.py`

**Interfaces:**
- Consumes: speed JSON files from Tasks 7 and 8 (`per_batch[].ids`, `per_batch[].output_ids`), or bench run directories (`result.json` `output_ids`).
- Produces: `agreement(reference: Mapping[str, Sequence[int]], other: Mapping[str, Sequence[int]]) -> dict` with `n_items`, `n_identical`, `share_identical`, `first_diff_token: {item_id: int | None}`, and `median_first_diff`. For dLLM runs given as run directories it also reports `first_diff_fwd` (the batch forward index of the first differing token, from `TokenRow.reveal_fwd`).

- [ ] **Step 1: Write the failing tests.**

```python
def test_identical_outputs_share_one():
def test_first_diff_token_index():
def test_refuses_different_item_sets():
def test_dllm_first_diff_forward_from_traces(tmp_path):
```

- [ ] **Step 2: Run them and confirm they fail.**
- [ ] **Step 3: Implement.** The CLI is `scripts/batch_agreement.py --reference FILE_OR_RUN --other FILE_OR_RUN [--json OUT]`.
- [ ] **Step 4: Run the tests and confirm they pass**, plus the full suite and ruff.
- [ ] **Step 5: Commit.** `feat(analysis): batch-vs-batch-1 agreement for dLLM and AR outputs`

### After Task 9 (human)

- Run the GPU test of Task 3 on the L4, plus `speed_dllm.py --memory-check` and `speed_ar.py --memory-check` (checkpoint 0, step 1).
- Review the PR. Its description links `vault/10-research/investigations/2026-11-07-batched-dllm-decoding.md` and lists the deviations: the two oracle patches; `keep` as the default; natural stop for the smoke ratio.
