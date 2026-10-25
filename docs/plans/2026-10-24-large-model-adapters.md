# Large-model adapters (Fast-dLLM v2 7B, LLaDA-8B-Instruct, Dream-7B-Instruct) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the three large models of the set through the single decode loop, each with a CPU oracle test and a human-run GPU parity test against its official sampler (identical tokens and NFE).

**Architecture:** Fast-dLLM v2 7B reuses the 1.5B adapter (byte-identical remote code). LLaDA reuses the MDLM adapter, generalised (mask id, several stop ids, suppressed ids before and after the argmax), with the dLLM `MDLMSampler` copy as oracle. Dream gets a new adapter (logit shift, `"full"` attention mask, sampled tokens, per-`alg` confidence) plus three harness contract changes: empty decode steps, an RNG in `DecodeState`, and an optional `StepView.score`.

**Tech Stack:** Python 3.11, torch 2.9.1 (cu128), transformers 4.57.6, pytest, uv.

**Spec:** `vault/10-research/investigations/2026-10-24-large-model-adapters.md` (sources, line references, Ciro's decisions). Read it first.

## Global Constraints

- Revisions (ADR-0008): Fast-dLLM v2 7B `0661abf5f9f0ee338970d091052a26c8efa51974`; LLaDA-8B-Instruct `08b83a6feb34df1a6011b80c3c00c7563e963b07`; Dream-v0-Instruct-7B `05334cb9faaf763692dcf9d8737c642be2b2a6ae`. Load with `trust_remote_code` pinned to the revision (ADR-0011); never vendor model code.
- Never copy code from `ML-GSAI/LLaDA` (no LICENSE). Dream's `generation_utils.py` is Apache-2.0: copy verbatim with the license file next to it. dLLM's copy already exists (`tests/support/official_mdlm.py`, `LICENSE-dLLM`).
- Agents never run `-m gpu` tests nor download weights; Ciro runs them on the L4 (`vault/55-runbooks/runbook-gcp-l4.md`).
- The trace schema stays `trace/0`, append-only; new fields optional with defaults.
- Tasks 3 and 4 change shared contracts (loop, `DecodeState`, `StepView`): they go to a PR with one human review. Tasks 1 and 2 merge to `main` directly after `uv run pytest` and `uv run ruff check .` pass.
- Code comments and docstrings cite sources as the existing adapters do (`[sourced: file Lx-Ly @rev]`).
- No new dependencies.

## Review Focus

1. LLaDA `steps` that do not split evenly (`steps % n_blocks != 0`, or `block % steps_per_block != 0`): the dLLM schedule and LLaDA's diverge there; `run.py` must refuse, not decode silently with another schedule (Task 2 test `test_llada_rejects_uneven_steps`).
2. A count rule that returns an empty selection forever: only rules that declare `allows_empty_steps` may return empty, and the Dream rule raises past its last step (Task 3 tests `test_planner_rejects_empty_from_rule_without_flag`, Task 4 `test_dream_schedule_raises_after_last_step`).
3. Trace and viewer with an empty `chosen` decode row (Task 3 test `test_trace_roundtrip_empty_step`).
4. Dream with `prompt + max_new_tokens > 2048` (README context limit): `run.py` refuses (Task 4 test `test_dream_rejects_long_context`).
5. Seeded runs: same seed twice gives the same Dream canvas; different seeds may differ (Task 4 test `test_dream_seed_reproducible`).

---

### Task 1: Fast-dLLM v2 7B

**Files:**
- Modify: `configs/models.yaml` (new entry `fast-dllm-v2-7b`)
- Modify: `scripts/run.py:112-135` (one shared v2 profile for both keys; docstring example)
- Modify: `tests/gpu/test_parity_gpu.py` (parametrize the model key)
- Test: `tests/unit/test_registry.py`, `tests/integration/test_run_cli.py`

**Interfaces:**
- Produces: registry key `fast-dllm-v2-7b`; `PROFILES["fast-dllm-v2-7b"] is PROFILES["fast-dllm-v2-1.5b"]`.

- [ ] **Step 1: Failing tests.** In `test_registry.py`: `test_fast_dllm_v2_7b_entry` asserts `hf_id == "Efficient-Large-Model/Fast_dLLM_v2_7B"`, the revision above, `mask_token_id == 151665`, `paradigm == "block-diffusion"`, `loader == "AutoModelForCausalLM"`, `trust_remote_code is True`. In `test_run_cli.py`: `test_every_registry_model_has_a_profile` asserts `set(load_registry()) == set(PROFILES)`.
- [ ] **Step 2:** `uv run pytest tests/unit/test_registry.py tests/integration/test_run_cli.py -q` → both new tests FAIL.
- [ ] **Step 3:** Add the registry entry (same fields as the 1.5B, `note: vault/10-research/models/fast-dllm-v2.md`). In `run.py` bind one `V2_PROFILE` to both keys.
- [ ] **Step 4:** `uv run pytest -q` and `uv run ruff check .` → PASS.
- [ ] **Step 5: GPU test parametrization.** `test_parity_gpu.py`: model key from env `DLLM_PARITY_MODEL` (default `fast-dllm-v2-1.5b`), so `DLLM_PARITY_MODEL=fast-dllm-v2-7b uv run pytest -m gpu tests/gpu/test_parity_gpu.py -v -s -rsx` runs the same 14 cases on the 7B. Print the dtype and `torch.cuda.max_memory_allocated()` once per session. Update its docstring (human-run command for the 7B, bf16 on the L4). Not run by the agent: `uv run pytest --collect-only tests/gpu/test_parity_gpu.py` must collect.
- [ ] **Step 6:** Update `tests/README.md` (gpu row), `README.md`/`README.en.md` if they list models, `ARCHITECTURE.md` status line. Commit `feat: register Fast-dLLM v2 7B`.

### Task 2: LLaDA-8B-Instruct via a generalised MDLM adapter

**Files:**
- Create: `src/dllm_planners/models/mdlm.py` (`MDLMAdapter`, moved from `qwen3_mdlm.py`, generalised)
- Modify: `src/dllm_planners/models/qwen3_mdlm.py` (keeps its loader and constants; `Qwen3MDLMAdapter` becomes a thin subclass or alias with today's defaults, so existing tests keep passing unchanged)
- Create: `src/dllm_planners/models/llada.py` (`load_llada`, constants)
- Modify: `configs/models.yaml` (entry `llada-8b-instruct`), `scripts/run.py` (profile, validation, `--no-eos-suppress`)
- Test: `tests/oracle/test_llada_stub.py`, `tests/unit/test_registry.py`, `tests/integration/test_run_cli_llada.py`, `tests/gpu/test_parity_llada_gpu.py`

**Interfaces:**
- Produces: `MDLMAdapter(model, *, name: str, mask_id: int, stop_ids: tuple[int, ...], suppress_ids: tuple[int, ...] = (), begin_suppress_ids: tuple[int, ...] = (), softmax_dtype=None, top_k=5)`. `suppress_ids` are set to `-inf` before the argmax (dLLM `suppress_tokens`); `begin_suppress_ids` after the argmax and before the softmax (dLLM `begin_suppress_tokens`; LLaDA `confidence_eos_eot_inf`). `exclude_mask_logit=True` on the Qwen3 subclass means `suppress_ids=(mask_id,)`.
- Produces: `llada.MASK_TOKEN = "<|mdm_mask|>"`, `MASK_ID = 126336`, `EOS_ID = 126081`, `EOT_ID = 126348`, `STOP_IDS = (EOT_ID, EOS_ID)`, `DEFAULT_BEGIN_SUPPRESS = (EOS_ID, EOT_ID)`; `load_llada(entry, dtype, *, device="cuda", eos_suppress=True, **adapter_kwargs) -> tuple[MDLMAdapter, tokenizer]`.

- [ ] **Step 1: Failing oracle tests** (`tests/oracle/test_llada_stub.py`, mirroring `test_qwen3_mdlm_stub.py`, stub with LLaDA-like small ids: mask 63, EOS 61, EOT 62, `StubMDLMModel(stop_rate>0)` biased to emit them). Cases (max_new, block, steps): (32,32,32), (64,32,64), (64,32,32), (128,32,128); fp32 and bf16; each with `begin_suppress_tokens=[EOS, EOT]` and without. Assert canvas equal to `MDLMSampler.sample` and `model.n_calls` equal. Also `test_mdlm_adapter_begin_suppress_zeroes_confidence`: with begin-suppressed ids the chosen token can still be EOS but its `conf` is 0.
- [ ] **Step 2:** `uv run pytest tests/oracle/test_llada_stub.py -q` → FAIL (import).
- [ ] **Step 3:** Implement `MDLMAdapter` in `mdlm.py` (move the forward from `qwen3_mdlm.py`; `ModelSpec(name=name, stop_ids=stop_ids, ...)`); keep `qwen3_mdlm.Qwen3MDLMAdapter` working with its current signature.
- [ ] **Step 4:** `uv run pytest -q` → all PASS, including every existing Qwen3 test unchanged.
- [ ] **Step 5: Loader and registry.** Entry `llada-8b-instruct`: `hf_id GSAI-ML/LLaDA-8B-Instruct`, revision above, `mask_token_id 126336`, `paradigm full-diffusion`, `loader AutoModel`, `trust_remote_code true`, `default_dtype auto`, `note vault/10-research/models/llada-8b.md`. `load_llada` checks `tokenizer.convert_tokens_to_ids(MASK_TOKEN) == entry["mask_token_id"]` (the tokenizer's `mask_token_id` is `None`) and both stop ids by token string (`<|eot_id|>`, `<|endoftext|>`). Unit test with the tokenizer only, skipped when not cached (pattern of `tests/unit/test_words_qwen.py`).
- [ ] **Step 6: `run.py` profile** `llada-8b-instruct`: `GenerationBlocks`, default `--block-size 32`, `--steps` required with `--planner topk`, `StopPolicy(early_exit=False)`, chat template with no extra kwargs, `--no-eos-suppress` (default suppress on; recorded in the manifest regime as `begin_suppress_ids`). Validation: `max_new_tokens % block == 0`, `steps % n_blocks == 0`, `block % (steps // n_blocks) == 0`, else `parser.error` naming the rule. Tests in `test_run_cli_llada.py` (CPU, fake loader via monkeypatch as in `test_run_cli_qwen3.py`): `test_llada_rejects_uneven_steps` (e.g. new 128, block 32, steps 48), `test_llada_manifest_records_suppression`, `test_llada_no_eos_suppress_flag`. Verify `encode_prompt` adds no second BOS with the LLaDA template (test with the cached tokenizer, else skip).
- [ ] **Step 7: GPU test** `tests/gpu/test_parity_llada_gpu.py` (copy the structure of `test_parity_qwen3_mdlm_gpu.py`): oracle `MDLMSampler` with a tokenizer shim (`mask_token_id=126336`, `bos_token_id=126080`, `eos_token_id=126081`) and `begin_suppress_tokens=[126081, 126348]`; configs (max_new, block, steps) = (128,32,128), (128,32,64), (256,32,256); prompts `chat-es-short`, `chat-es-medium`, `chat-en-short`, `chat-en-math`; one case without suppression. Print `boundary_ties`, `mask_argmax`, dtype, peak memory. Collect-only check.
- [ ] **Step 8:** Docs: `tests/README.md`, `ARCHITECTURE.md`, `README.md`/`README.en.md`. Commit `feat: LLaDA-8B-Instruct adapter via a generalised MDLM adapter`.

### Task 3: Harness contracts for Dream (empty steps, RNG, score) — PR

**Files:**
- Modify: `src/dllm_planners/decoding/types.py` (`DecodeState.rng`, `StepView.score`)
- Modify: `src/dllm_planners/decoding/loop.py` (accept empty selections; `decode(..., rng=None)`)
- Modify: `src/dllm_planners/decoding/planners/planner.py` (empty only if the count rule allows it), `grouping.py` (`CoReveal` uses `score` when set)
- Modify: `src/dllm_planners/trace/*` and `web/src/lib/**` only if an empty `chosen` breaks them
- Test: `tests/unit/test_types.py`, `tests/unit/test_planner.py`, `tests/integration/test_loop_full.py`, trace tests

**Interfaces:**
- Produces: `DecodeState.rng: torch.Generator | None = None` (last field, default None; `None` means the device's global generator, as the official samplers use). `decode(adapter, planner, windows, stop, prompt_ids, max_new_tokens, *, rng: torch.Generator | None = None)` stores it in the initial state.
- Produces: `StepView.score: torch.Tensor | None = None` (last field). Ranking score when the model's official rule is not the token probability; same dtype as the official computation. `CoReveal.units` uses `view.score if view.score is not None else view.conf`.
- Produces: count rules may define `allows_empty_steps: ClassVar[bool] = True`; `Planner.select` returns a `Selection` with empty `positions`/`why`/`units` only for such rules, and raises otherwise (as today).
- Loop: an empty selection is recorded as a decode `StepRecord` with `chosen=()`, `group=None`, and the forward is counted; the state is unchanged except the counters.

- [ ] **Step 1: Failing tests:** `test_planner_rejects_empty_from_rule_without_flag`; `test_planner_allows_empty_with_flag` (a test-only rule with the flag returning no units); `test_loop_counts_empty_steps` (fake adapter + a test rule revealing `[0, 1, 0, 2, ...]`: NFE equals the number of entries, canvas complete, empty rows have `chosen == ()`); `test_coreveal_prefers_score`; `test_decode_passes_rng_to_state` (fake adapter records `state.rng`); `test_trace_roundtrip_empty_step` (write and read back a run with an empty decode row; API sample bundle loads).
- [ ] **Step 2:** Run them → FAIL.
- [ ] **Step 3:** Implement. Keep every existing invariant check in `_run_window` for non-empty selections.
- [ ] **Step 4:** `uv run pytest -q`, `uv run ruff check .`, `pnpm --dir web test` → PASS (all existing tests unchanged).
- [ ] **Step 5:** Update `ARCHITECTURE.md` (invariants: "returns a subset of the candidates, empty only for rules that allow empty steps; the forward still counts"; RNG no longer "planned"). Commit `feat(decoding): empty decode steps, DecodeState.rng and StepView.score`.

### Task 4: Dream-7B-Instruct adapter — PR (same branch as Task 3)

**Files:**
- Create: `tests/support/official_dream.py` (verbatim `generation_utils.py` @ rev above, lint off as `official_mdlm.py`), `tests/support/LICENSE-Dream` (Apache-2.0 text), `tests/oracle/test_official_dream_verbatim.py` (hash guard)
- Create: `tests/support/stub_dream_model.py` (stub with `DreamGenerationMixin`; logits from the whole sequence; `__call__(x, attention_mask, tok_idx)`; counts calls)
- Create: `src/dllm_planners/models/dream.py` (`DreamAdapter`, `load_dream`)
- Modify: `src/dllm_planners/decoding/planners/count.py` + `schedules.py` (`DreamScheduledTopK`, `dream_transfer_count`), `planner.py` (`build_planner("top-k-schedule-dream", steps=..., n_masked=...)`)
- Modify: `configs/models.yaml` (entry `dream-7b-instruct`), `scripts/run.py` (profile; `--temperature`, `--top-p`, `--alg`)
- Test: `tests/unit/test_schedules.py`, `tests/oracle/test_dream_stub.py`, `tests/integration/test_run_cli_dream.py`, `tests/gpu/test_parity_dream_gpu.py`

**Interfaces:**
- Consumes: Task 3 (`DecodeState.rng`, `StepView.score`, `allows_empty_steps`).
- Produces: `dream_transfer_count(n_masked_now: int, step: int, steps: int, eps: float = 1e-3) -> int`: `timesteps = torch.linspace(1, eps, steps + 1)` (float32), `s, t = timesteps[step + 1], timesteps[step]`, `int(torch.tensor(float(n_masked_now)) * (1 - s / t))` for `step < steps - 1`, else `n_masked_now` [sourced: generation_utils.py L405, L436-L437 @05334cb9]. Match the official tensor ops exactly (dtype and order).
- Produces: `DreamScheduledTopK(steps: int, n_masked: int, eps: float = 1e-3)`, `name = "top-k-schedule-dream"`, `allows_empty_steps = True`. Step index = `state.counters.nfe_decode` (forwards before this one; Dream has no prefill or commit). Raises if the canvas is not one window of `n_masked` slots, or if `step >= steps`. Selection: `torch.topk` on a canvas-length vector, `-inf` off-candidates, in `units.score` dtype (as `ScheduledTopK`).
- Produces: `DreamAdapter(model, *, mask_id=151666, stop_ids=(151643, 151645), alg="entropy", temperature=0.0, top_p=None, top_k=None, top_k_view=5)`. `alg` in `{"maskgit_plus", "topk_margin", "entropy"}` (`origin` and `alg_temp > 0` raise `NotImplementedError`). `forward_window`: requires the window to end the canvas (SingleWindow); calls `model(canvas, "full", None)` [sourced: L401-L411]; applies the logit shift `cat([logits[:, :1], logits[:, :-1]], 1)` [L412]; on the masked rows runs the official `sample_tokens` logic (temperature, `top_p_logits`, `top_k_logits`, softmax, `Categorical` sample with `generator=state.rng` via `torch.multinomial` on the normalised probs exactly as `Categorical.sample` does, argmax fallback, then the `alg` confidence) [L58-L90]. `tok` = sampled/argmax token, `conf` = its probability, `score` = the `alg` confidence; `ModelSpec(name="dream-7b-instruct", logit_shift=True, native_block=None)`.
- Produces: `load_dream(entry, dtype, *, device="cuda", **adapter_kwargs)` (AutoModel; checks `<|mask|>` is 151666 and both stop strings).

- [ ] **Step 1:** Copy `generation_utils.py` verbatim + license + hash guard test; stub model. `uv run pytest tests/oracle/test_official_dream_verbatim.py` → PASS.
- [ ] **Step 2: Failing tests.** `test_schedules.py`: `test_dream_transfer_count_matches_official` (compare with the copied `_sample` arithmetic over a grid of n_masked 1..300 × steps {1, 7, 64, 128, 256, 512}); `test_dream_schedule_raises_after_last_step`. `test_dream_stub.py`: canvas and call count equal to the official sampler for (prompt 10, new 32/64), steps ∈ {new, new/2, 2·new} (the last has empty steps), `alg ∈ {maskgit_plus, topk_margin, entropy}`, `temperature ∈ {0, 0.1 with top_p 0.9}`, fp32 and bf16, with `torch.manual_seed(s)` before each of the two runs; `test_dream_seed_reproducible`.
- [ ] **Step 3:** Run → FAIL.
- [ ] **Step 4:** Implement `dream_transfer_count`, `DreamScheduledTopK`, `build_planner` support, `DreamAdapter`.
- [ ] **Step 5:** `uv run pytest -q` → PASS.
- [ ] **Step 6: Registry and `run.py`.** Entry `dream-7b-instruct`: `hf_id Dream-org/Dream-v0-Instruct-7B`, revision above, `mask_token_id 151666`, `paradigm full-diffusion`, `loader AutoModel`, `trust_remote_code true`. Profile: `SingleWindow`, `StopPolicy(early_exit=False)`, `--planner topk --steps` maps to `top-k-schedule-dream`; flags `--alg` (default `entropy`), `--temperature` (default 0.1), `--top-p` (default 0.9) — the authors' eval recipe (`eval_instruct/eval.sh`); `--seed` seeds the global generator (already done) and is recorded. Refuse `prompt + max_new_tokens > 2048`. Manifest regime records alg, temperature, top_p, eps, steps. Tests in `test_run_cli_dream.py` incl. `test_dream_rejects_long_context`.
- [ ] **Step 7: GPU test** `tests/gpu/test_parity_dream_gpu.py`: oracle `model.diffusion_generate` on the same model object; cases (max_new, steps) = (128,128), (256,256), (128,256); `alg="entropy", temperature=0.1, top_p=0.9` with seeds 0 and 1, plus `alg="maskgit_plus", temperature=0`; same seed set with `torch.manual_seed` before each run; compare canvas and NFE == `steps`; print ties, dtype, peak memory. Collect-only check.
- [ ] **Step 8:** Docs (`tests/README.md`, `ARCHITECTURE.md`, READMEs). Commit `feat: Dream-7B-Instruct adapter`; open the PR for Tasks 3-4 linking the research note.

### Task 5: GPU runs (Ciro, on the L4) and vault

- [ ] Ciro runs, in this order, after each task lands: Task 1 7B parity; Task 2 LLaDA parity; Task 4 Dream parity (downloads: 7B 15.2 GB, LLaDA ~16 GB, Dream ~15.2 GB).
- [ ] Agent writes the session log with the measured results (n, dtype, GPU, peak memory, ties) and updates the model notes and `open-questions` (stop ids actually emitted, memory, bf16 parity).
