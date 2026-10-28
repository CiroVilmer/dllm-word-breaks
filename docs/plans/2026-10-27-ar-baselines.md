# AR baselines Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add one autoregressive (AR) baseline per dLLM family to the decoding harness. Each AR model runs through the same single decode loop, emits the same trace/0, and enters bench, metrics, API and viewer as a labelled control. A separate AR-only script measures wall clock on the GCP L4.

**Architecture:**
- An `ARAdapter` runs inside `decode()`. It uses a full-prompt prefill that forces the first token, then one counted forward per token, with an HF `DynamicCache`. A one-slot window policy (`OneSlotWindow`) supplies the slots. Every token is one forward, so `kept_tokens_per_reveal_fwd == 1.0` and co-reveal is zero by construction.
- The registry gains `paradigm: autoregressive` entries. Each entry lists its paired dLLMs (`pairs`), and each pair fixes the stop set and the prompt source. Nothing is inferred from the model name.
- The bench gains a rate kind `autoregressive`. It resolves to the planner `top-k` with `k=1`. Reference detection never picks an AR cell, and the paired analysis reports `no_reference` for it.
- `scripts/speed_ar.py` is a separate, untraced, AR-only timing script (see Speed decision below).

**Tech Stack:** Python 3.11, torch 2.9.1, transformers 4.57.6, huggingface_hub, pytest, ruff (all existing). FastAPI and pydantic (existing). Next.js 16, React, TypeScript, `node --test` (existing). No new dependencies.

**Spec:**
- `vault/10-research/investigations/2026-10-27-ar-baselines-harness.md` (the design; §4 options A and B, §5 first step). This plan implements §4 option A and the option B script in the form decided below.
- Issue #12 is context only. It was written by an AI and is not verified (`literature/_manifests/D-ar-vs-dllm.md` section 1). Nothing in this plan depends on its claims.

## Global Constraints

- Decisions already made by Ciro (2026-10-27), not reopened:
  - Mapping: `qwen3-0.6b-mdlm` -> Qwen3-0.6B; `fast-dllm-v2-1.5b` -> Qwen2.5-1.5B-Instruct; `fast-dllm-v2-7b` and `dream-7b-instruct` -> Qwen2.5-7B-Instruct; `llada-8b-instruct` -> Meta-Llama-3-8B-Instruct (gated, access pending).
  - First step: AR adapter inside the existing loop, emitting the same trace. Plus a separate speed script for wall clock, to run on the GCP L4 later.
  - Out of scope for this plan: vLLM, speculative decoding, batch size > 1 in the trace loop, new dependencies.
  - Downloads approved: Qwen3-0.6B and Qwen2.5-1.5B-Instruct, on the laptop only. Qwen2.5-7B and Llama-3-8B only on the L4, later, after asking.
- Revisions (HF commit SHAs, pinned in `configs/models.yaml`, ADR-0010):
  - `Qwen/Qwen3-0.6B` @ `c1899de289a04d12100db370d81485cdf75e47ca`
  - `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
  - `Qwen/Qwen2.5-7B-Instruct` @ `a09a35458c702b33eeacc393d103063234e8bc28`
  - `meta-llama/Meta-Llama-3-8B-Instruct` @ `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2` (gated, manual approval)
- Generation configs were read through WebFetch at the pinned SHAs (2026-10-27). WebFetch's small model returned them, so they are `[sourced: secondhand]`. Task 1 re-checks them with `curl`. Expected values:
  - Qwen3-0.6B: `do_sample: true`, `temperature: 0.6`, `top_k: 20`, `top_p: 0.95`, `eos_token_id: [151645, 151643]`, `pad_token_id: 151643`, no `repetition_penalty`.
  - Qwen2.5-1.5B-Instruct: `repetition_penalty: 1.1`, `temperature: 0.7`, `top_p: 0.8`, `top_k: 20`, `eos_token_id: [151645, 151643]`, `pad_token_id: 151643`.
  - Qwen2.5-7B-Instruct: as above but `repetition_penalty: 1.05`.
  - Llama-3-8B-Instruct: 401 from WebFetch. Unverified until access lands.
- Chat template facts (Qwen3 `enable_thinking=False` appends `<think>\n\n</think>\n\n`; no default system message in Qwen3 or in the LLaDA template; the Qwen2.5 default system is `You are a helpful assistant.` in the dLLM template and `You are Qwen, created by Alibaba Cloud...` in Qwen2.5-Instruct) come from summaries and the research note's hash comparison. They are `[hypothesis]` until the tokenizer-only tests in Task 3 pass.
- Every generation parameter is passed explicitly. The shared helper (`harness_generation_config`, Task 2) sets `do_sample=False`, `num_beams=1`, `temperature=None`, `top_p=None`, `top_k=None`, `repetition_penalty=1.0`, `eos_token_id` = the pair's stop set, `pad_token_id`, `max_new_tokens`. The model's own `generation_config` is never patched.
- Schema: trace/0 stays. No field is added, removed or made nullable (AC1).
- Merge path: one PR for the whole branch, with human review. The registry, the bench rate kind, the `RunConfig` field and the `ModelSpec` semantics are shared contracts (AGENTS.md). Commit per task on `cv/feat-ar-baselines` (cut from `main`, c6a8e92). Do not merge per task.
- No `Co-Authored-By` trailers. Never commit `runs/`, `results/*/metrics/` or weights.
- GPU tests (`@pytest.mark.gpu`) are written, but agents do not run them. The human runs them.

## Review Focus

1. Existing bench cells keep their `cell_id`, so `results/h001-smoke/report.json` is not stale and resume is not refused. Owner: Task 3 (`test_existing_cell_ids_unchanged`).
   An AR cell id also hashes what its pair fixes (`pair`: stop set, prompt source, paired dLLM key and revision), so a registry change marks old AR cells as not done (final review I1; `test_ar_cell_id_pinned`, `test_ar_cell_id_changes_with_the_pair_registry_values`).
2. A repo `generation_config` default never leaks into an AR decode (repetition penalty, top-k, top-p, an extra eos). Owner: Task 2 (`test_ar_generation_config_leak`).
3. An AR cell never becomes the paired reference, and the paired output never shows a number for it that looks like a dLLM effect. Owner: Task 4 (`test_reference_kind_none_for_ar`, `test_paired_ar_group_no_reference`).
4. Llama never receives the Qwen/LLaDA token ids (different tokenizer). Owner: Task 3 (`test_llama_prompt_own_template`).
5. A gated download without access (401/403) gives a readable message, not a traceback, and nothing is downloaded by default. Owner: Task 1 (`test_download_gated_message_401_403`).

## Acceptance Criteria

Each criterion names the test that proves it. Test names are the contract.

- **AC1 Merge and schema.** One PR. trace/0 unchanged: no edits to `trace/schema.py` (guarded indirectly by `test_committed_openapi_matches_the_app`, tests/integration/test_api_openapi_drift.py, since the API models embed the trace models). `test_ar_trace_validates_trace0` (tests/integration/test_bench_ar.py) validates an AR manifest, every `result.json` and every `steps.jsonl` row against the pydantic models; `test_ar_manifest_validates_against_trace0` (tests/unit/test_ar_manifest.py) is the manifest-only check on the tiny adapter. The field mapping is in Architecture.
- **AC2 Decoding params.** `test_generation_config_explicit` checks every field of the helper. `test_ar_manifest_effective_decoding` checks that `regime.decoding` records the effective values. `test_ar_generation_config_leak` checks that a leaking repo default fails parity and that the test would catch it.
- **AC3 Prompt parity.** Qwen pairs: `test_ar_prompt_ids_equal_dllm` (tokenizer-only, skips when not cached) checks that the AR prompt ids equal the paired dLLM's ids for every dataset item, with Qwen3 `enable_thinking=False`. Llama: `test_llama_prompt_own_template`. Qwen3 no-`<think>` output check on real weights: `test_qwen3_ar_no_think_block` (tests/gpu/test_parity_ar_gpu.py; gpu, written, not run: 8 dataset items through `prompt_encoder`, 256 new tokens, no `<think>`/`</think>` id in the output).
- **AC4 Stop and NFE.** `test_ar_stop_set_matches_pair` (compares each registry pair's stop set with the dLLM adapter's constants; `test_ar_stop_set_is_the_pairs` checks that the pair flows to the loader kwargs and `StopPolicy`). `test_ar_nfe_equals_generated_tokens`: `nfe_total == n_generated`, `nfe_by_role == {prefill: 1, decode: n-1}`. `test_ar_co_reveal_zero` (tests/integration/test_bench_ar.py; replaces the planned `test_ar_kept_tokens_per_reveal_fwd_one` and `test_ar_zero_co_reveal`): no co-revealed word and `kept_tokens_per_reveal_fwd == 1.0` exactly. `test_ar_prefill_computes_only_the_recorded_logit_positions` (tests/oracle/test_ar_tiny_parity.py): the prefill computes the one logit row it records. `test_report_ar_control_note`: the report labels AR co-reveal as a control, not a measured planner effect.
- **AC5 Tests without weights.** `test_ar_tiny_parity[qwen2|qwen3|llama]`: loop vs `model.generate` greedy on CPU, fp32, from `from_config` random tiny models, in the normal suite. `tests/gpu/test_parity_ar_gpu.py` is written and not run.
- **AC6 Speed.** AR-only, labelled `"scope": "ar-only"` in the output and docs. `test_speed_scope_ar_only`, `test_speed_refuses_dllm_key`, `test_speed_sync_only_at_ends`.
- **AC7 Bench.** `test_ar_spec_plan_score_aggregate`: a spec with an AR cell passes plan, score and aggregate. `test_paired_ar_group_no_reference`. `test_reference_kind_none_for_ar`. `test_api_experiment_lists_paradigm`. `ar_label_in_viewer` (node test, web/src/lib/theme/label.test.ts; the name has no `test_` prefix).
- **AC8 Llama gated.** `test_llama_entry_gated`. `test_download_gated_message_401_403`. Llama is never downloaded or run by the agents.
- **AC9 Docs.** Task 7 checklist, verified by `test_docs_mention_speed_script` and `test_docs_mention_autoregressive_kind` (tests/unit/test_docs_ar.py, replacing the planned `test_docs_mention_ar`; grep-level check that ARCHITECTURE, README.md and README.en.md mention the speed script and the `autoregressive` rate kind).

### Trace mapping (trace/0, no schema change)

| Field | AR value and reason |
|---|---|
| `ModelInfo.mask_id` | `vocab_size` (sentinel). Outside the logit range, so argmax never emits it. The adapter never feeds a slot to the model. |
| `ModelInfo.mask_token` | `""` (literal). `runs/config.py` must not call `convert_ids_to_tokens` for AR. |
| `ModelInfo.paradigm` | `"autoregressive"` (from the registry). |
| `ModelInfo.stop_ids`, `vocab_size` | The pair's stop set; `config.vocab_size`. |
| Prefill `StepRow` (fwd 0) | `role: prefill`, `block: null`, `win: [0, P]`, `n_masked_total: 0`, `cand: []`, `chosen: [P]`, `tok: [t1]`, `why: ["forced:prefill_argmax"]`, `group: 0`, `units: null`, `cost.q_tokens: P`, `cost.n_logit_pos: 1`. |
| Decode `StepRow` (fwd k >= 1) | `role: decode`, `block: slot`, `win: [slot, slot+1]`, `n_masked_total: 1`, `n_masked_win: 1`, `cand: [slot]`, `conf: [p]`, `entropy` over the full vocab, `top_ids`/`top_p` top-5 over the vocab, `chosen: [slot]`, `tok: [argmax]`, `why` from the `top-k` rule, `chosen_rank: [0]`, `group: step index`, `units: [[slot]]`, `cost.q_tokens: 1`, `cost.n_ctx` the cache length after the feed, `cost.n_logit_pos: 1`. |
| `TokenRow` | `reveal_fwd` = forward index; `reveal_group` = the step's own group (singleton); `reveal_unit: 0`; `forced: true` only for token 1. |
| `Totals` | `nfe_by_role: {prefill: 1, decode: n-1}`; `nfe_total == n_generated`; `nfe_per_token == 1.0`. |
| `manifest.regime` (free dict) | `decoding` (the effective values), `prompt_source` (`{source, dllm}` or `{source: "own-template"}`), `cache_mode`, `stop_policy`. No schema change. |
| `manifest.sampling` | Existing shape: `{temperature: 0, top_p: null, seed}`. |

Prefill accounting: the dLLM side counts its prefill in `nfe_total` under `prefill` when the adapter reports a cost (`decoding/loop.py` `_apply_prefill`). Fast-dLLM v2 reports one. Qwen3 MDLM reports `cost=None` (`models/mdlm.py` `prefill`), so its prefill count is 0. The AR prefill is a real forward that yields token 1, so it is counted, the same way Fast-dLLM counts its prefill.

---

### Task 1: AR registry entries and the gated download path

**Files:**
- Modify: `configs/models.yaml` (four AR entries)
- Modify: `scripts/download_models.py` (catch 401/403, print one clear line, exit 1)
- Test: `tests/unit/test_registry_ar.py`, `tests/unit/test_download_gated.py`

**Interfaces:**
- Produces registry keys: `qwen3-0.6b-ar`, `qwen2.5-1.5b-instruct-ar`, `qwen2.5-7b-instruct-ar`, `llama-3-8b-instruct-ar`.
- Each entry has: `hf_id`, `revision`, `paradigm: autoregressive`, `loader: AutoModelForCausalLM`, `trust_remote_code: false`, `mask_token_id: null`, `default_dtype: auto`, `note` (the research note path), `pairs` (map from dLLM key to `{stop_ids: [...], prompt: "dllm-ids" | "own-template"}`).
- `pairs` values:
  - `qwen3-0.6b-ar`: `qwen3-0.6b-mdlm` -> `{stop_ids: [151645], prompt: dllm-ids}`
  - `qwen2.5-1.5b-instruct-ar`: `fast-dllm-v2-1.5b` -> `{stop_ids: [151645], prompt: dllm-ids}`
  - `qwen2.5-7b-instruct-ar`: `fast-dllm-v2-7b` -> `{stop_ids: [151645], prompt: dllm-ids}`; `dream-7b-instruct` -> `{stop_ids: [151645, 151643], prompt: dllm-ids}`
  - `llama-3-8b-instruct-ar`: `llada-8b-instruct` -> `{stop_ids: [128009, 128001], prompt: own-template}`, and `gated: true`. The Llama stop ids are `[hypothesis]` from prior knowledge of the Llama 3 tokenizer, unverified until access lands.
- Produces: `download_models.GATED_HINT` (one line naming the model page and "request access, then set HF_TOKEN").

**Steps:**
- [ ] **Step 1: Re-check the generation configs with curl.** Run `curl -sL https://huggingface.co/Qwen/Qwen3-0.6B/raw/c1899de289a04d12100db370d81485cdf75e47ca/generation_config.json` (and the other three at their SHAs). Compare with the Global Constraints values. Record any mismatch in the PR description and stop before Step 2 if one is found.
- [ ] **Step 2: Write the failing tests.**
  - `test_ar_entries_pinned_to_commit_shas`: each of the four `revision` values equals the 40-hex SHA in Global Constraints.
  - `test_ar_entries_have_pairs_and_no_mask`: `paradigm == "autoregressive"`, `mask_token_id is None`, `pairs` as listed above.
  - `test_llama_entry_gated`: `gated is True` and no other AR entry has `gated`.
  - `test_download_gated_message_401_403`: monkeypatch `snapshot_download` to raise `HfHubHTTPError` with `response.status_code` 401, then 403, and `GatedRepoError`. Assert exit status 1, the message contains `GATED_HINT`, and there is no traceback on stderr.
  - `test_download_no_default_selection`: running the script with no model ids is an argparse error, and nothing is downloaded. Llama is downloaded only when named explicitly.
- [ ] **Step 3: Run the tests to verify they fail.** `uv run pytest tests/unit/test_registry_ar.py tests/unit/test_download_gated.py -v`. Expected: FAIL (keys missing).
- [ ] **Step 4: Add the registry entries and the 401/403 handling.** Catch `huggingface_hub.errors.HfHubHTTPError` and check `response.status_code in (401, 403)`; catch `GatedRepoError` the same way. Other errors propagate unchanged.
- [ ] **Step 5: Run the tests to verify they pass.** Same command. Expected: PASS.
- [ ] **Step 6: Human-run download (approved, laptop only).** `uv run python scripts/download_models.py qwen3-0.6b-ar qwen2.5-1.5b-instruct-ar`. Not run by agents. Llama and the 7B entries are not downloaded.
- [ ] **Step 7: Commit.** `git commit -m "feat(models): AR registry entries and gated download message"`

---

### Task 2: AR adapter, one-slot windows and the shared generation config

**Files:**
- Create: `src/dllm_planners/models/ar.py` (`ARAdapter`, `harness_generation_config`, `load_ar`)
- Modify: `src/dllm_planners/decoding/windows.py` (add `OneSlotWindow`)
- Create: `tests/support/tiny_ar.py` (tiny random configs for Qwen2, Qwen3 and Llama, built with `from_config`)
- Test: `tests/unit/test_windows_oneslot.py`, `tests/unit/test_generation_config.py`, `tests/oracle/test_ar_tiny_parity.py`, `tests/gpu/test_parity_ar_gpu.py` (gpu marker, written, not run)

**Interfaces:**
- Produces `OneSlotWindow` (frozen dataclass) with `n_blocks(max_new_tokens) -> max(max_new_tokens - 1, 0)` and `open_block(state, block_idx, mask_id, max_new_tokens) -> (DecodeState, tuple[Window])`. Each block extends the canvas by one sentinel slot and yields `Window(start=slot, end=slot+1, block_start=slot, block_end=slot+1, region_start=slot)`.
- Produces `harness_generation_config(stop_ids: tuple[int, ...], pad_id: int, max_new_tokens: int) -> transformers.GenerationConfig` with the explicit values in Global Constraints. The implementer confirms that transformers 4.57.6 accepts `temperature=None` and `top_p=None`. If it does not, use the value that disables sampling and record it.
- Produces `ARAdapter(model, *, name, stop_ids, top_k=5)`. Its `spec` is `ModelSpec(name, mask_id=model.config.vocab_size, stop_ids, native_block=None, logit_shift=True)`. `logit_shift=True` records that the logit at slot-1 predicts slot. Grep confirms no code branches on the flag.
  - `prefill(prompt_ids) -> Prefill(cache, cost=ForwardCost(P, P, 1), forced=(Forced(pos=P, token=argmax, conf, REASON_PREFILL_ARGMAX),))`. One forward over the full prompt with `use_cache=True`. The forced token is the argmax of the last logits, so it is counted once, as prefill.
  - `forward_window(state, window) -> StepView`: feeds `tokens[slot-1]` with the cache (one token), returns `pos=[slot]`, the argmax, its probability, entropy over the vocab and top-5. `cost=ForwardCost(1, cache_len, 1)`.
  - `after_window(state, window) -> None`.
- `load_ar(entry, dtype, *, device="cuda", pair) -> (ARAdapter, tokenizer)`: verifies that the stop ids of `pair` exist in the tokenizer (`<|im_end|>` is 151645, `<|eot_id|>` is 128009) and that `pad` is a valid id, then loads `AutoModelForCausalLM` at the pinned revision.

Adapter design notes: the cache is a HF `DynamicCache` that the forward mutates in place, as Fast-dLLM v2 does. The adapter checks that the fed id is never the sentinel. The first generated token is revealed by `_apply_forced` at position P (append), so the first decode window opens slot P+1 and the total length is `1 + (max_new_tokens - 1) = max_new_tokens`.

**Steps:**
- [ ] **Step 1: Write the failing tests.**
  - `test_oneslot_n_blocks`: `n_blocks(N) == N-1` and `n_blocks(1) == 0`.
  - `test_oneslot_window_extends_one_slot`: after `open_block`, `tokens` grows by exactly 1 and the window covers that slot.
  - `test_generation_config_explicit`: `do_sample is False`, `num_beams == 1`, `temperature is None`, `top_p is None`, `top_k is None`, `repetition_penalty == 1.0`, `eos_token_id == list(stop_ids)`, `pad_token_id == pad`, `max_new_tokens == N`.
  - `test_ar_tiny_parity[qwen2|qwen3|llama]` (CPU, fp32): decode with `ARAdapter` + `TopK(k=1)` + `OneSlotWindow` + `StopPolicy(early_exit=True)` vs `model.generate(prompt, generation_config=harness_generation_config(...))`. Assert equal `output_ids` for N=16 with a stop id absent from the random model's output, and for a stop id that the model emits at step 3 (checks truncation).
  - `test_ar_length_equals_generate_max_new_tokens`: with no stop emitted, the output length is exactly N.
  - `test_ar_nfe_equals_generated_tokens`: `counters.nfe_total == n_generated` and `nfe_by_role == {prefill: 1, decode: n-1}`.
  - `test_ar_sentinel_never_fed`: a forward spy records every input id; none equals `vocab_size`.
  - `test_ar_generation_config_leak`: set `model.generation_config` to the Qwen2.5-7B repo values (`repetition_penalty: 1.05`, `do_sample: true`, `top_k: 20`, `top_p: 0.8`, `eos_token_id: [151645, 151643]`). Assert parity with the harness config still holds. Negative control: `model.generate` with the repo defaults left in must differ from the loop on at least one of the fixed prompts. If no prompt differs, switch the fixture to a tiny model with a larger repetition penalty; the test must be able to fail.
  - `test_parity_ar_gpu` (`@pytest.mark.gpu`): loads the real weights of Qwen3-0.6B and Qwen2.5-1.5B-Instruct and compares 3 dataset prompts against `generate`. Written, not run.
- [ ] **Step 2: Run the tests to verify they fail.** `uv run pytest tests/unit/test_windows_oneslot.py tests/unit/test_generation_config.py tests/oracle/test_ar_tiny_parity.py -v`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `OneSlotWindow`, `harness_generation_config`, `ARAdapter` and `load_ar` with the signatures above. Attention is `sdpa` (the default). Record the effective `attn_implementation` in `regime.decoding`.
- [ ] **Step 4: Run the tests to verify they pass.** Same command, plus `uv run pytest tests/oracle -v`. Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -m "feat(models): AR adapter with one-slot windows and explicit generation config"`

---

### Task 3: Profiles, RunConfig pairing, prompt parity, manifest and cell_id stability

**Files:**
- Modify: `src/dllm_planners/runs/profiles.py` (one AR `ModelProfile` factory; the four AR keys in `PROFILES`)
- Modify: `src/dllm_planners/runs/config.py` (`RunConfig.pairs_with`, `validate_config`, `resolve_defaults`, `encode_prompt` route for `own-template`, `make_manifest` literal mask token, `regime.decoding`, `regime.prompt_source`)
- Modify: `src/dllm_planners/bench/spec.py` (`cell_id` canonical dict omits fields equal to their `RunConfig` default)
- Modify: `scripts/run.py` (`--pairs-with`; dLLM-only flags are rejected for AR)
- Test: `tests/unit/test_ar_profile.py`, `tests/unit/test_ar_manifest.py`, `tests/unit/test_ar_prompt_parity.py`, `tests/unit/test_cell_id_stability.py`

**Interfaces:**
- Consumes: `ARAdapter`, `OneSlotWindow`, `harness_generation_config`, `load_ar` (Task 2); the registry `pairs` map (Task 1).
- Produces `RunConfig.pairs_with: str | None = None`. `resolve_defaults` sets it to the sole key of `pairs` when there is one. With several pairs and no value, `validate_config` returns one problem: `--pairs-with is required; one of ...`.
- Produces `ar_pair(entry, pairs_with) -> PairSpec(stop_ids: tuple[int, ...], prompt: Literal["dllm-ids", "own-template"], dllm: str)`.
- Produces the prompt route: `dllm-ids` loads only the paired dLLM's tokenizer (tokenizer-only, no weights) and renders with that tokenizer and its chat kwargs, then uses those ids for the AR model. `own-template` renders the same messages with the AR tokenizer and no system message.
- `cell_id` (`bench/spec.py`): the canonical JSON is built from `asdict(resolve_defaults(cfg))` with every key whose value equals the `RunConfig` default removed. This keeps existing hashes stable when the new field is left at its default.
- `run_slug(cfg)` for AR: `"{model}-topk-1"`.

**Steps:**
- [ ] **Step 1: Write the failing tests.**
  - `test_existing_cell_ids_unchanged`: for `configs/experiments/h001-smoke.yaml`, the six `cell_id` values equal `["3b70b3b90619", "a3ea38138929", "6edf506368bc", "30cb89c6c2a7", "92e2e90f0b33", "74865f10dec2"]`, the ones committed in `results/h001-smoke/report.json`.
  - `test_pairs_with_required_when_ambiguous`: `qwen2.5-7b-instruct-ar` without `pairs_with` returns a problem; with `dream-7b-instruct` it resolves.
  - `test_pairs_with_default_for_sole_pair`: `qwen3-0.6b-ar` resolves `pairs_with` to `qwen3-0.6b-mdlm`.
  - `test_ar_manifest_effective_decoding`: `regime.decoding` equals the helper's values, `mask_token == ""`, `regime.prompt_source` is set, `model.paradigm == "autoregressive"`.
  - `test_ar_mask_token_literal`: `convert_ids_to_tokens` is not called for an AR manifest (spy).
  - `test_ar_prompt_ids_equal_dllm` (tokenizer-only; skips when the tokenizer is not cached, like `test_words_qwen.py`): for the Qwen pairs, the AR prompt ids equal the paired dLLM's ids for every dataset item, with `enable_thinking=False`.
  - `test_qwen25_prompt_has_default_system`: the rendered Qwen2.5 pair prompt starts with `<|im_start|>system\nYou are a helpful assistant.`
  - `test_qwen3_prompt_ends_with_empty_think`: both Qwen3 sides end with `<think>\n\n</think>\n\n`.
  - `test_llama_prompt_own_template` (skips when the gated tokenizer is not cached): the AR ids come from the Llama template, the LLaDA ids are not used, and neither side has a system message.
  - `test_cli_rejects_dllm_flags_for_ar`: `--tau` and `--steps` with an AR model give a parser error.
- [ ] **Step 2: Run the tests to verify they fail.** `uv run pytest tests/unit/test_cell_id_stability.py tests/unit/test_ar_profile.py tests/unit/test_ar_manifest.py tests/unit/test_ar_prompt_parity.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the fields, the profile, the prompt route, the manifest and the cell hash as specified. Do not change any other cell's hash.
- [ ] **Step 4: Run the tests to verify they pass.** Same command. The skipped tokenizer tests are reported as skips, not passes. Then `uv run pytest tests/unit tests/integration/test_run_cli.py -q`. Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -m "feat(runs): AR profiles, pairing and prompt parity; keep cell ids stable"`

---

### Task 4: Bench integration, reference detection and the report

**Files:**
- Modify: `src/dllm_planners/bench/spec.py` (rate kind `autoregressive`, cell key `pairs_with`, single-seed rule, slug `ar`)
- Modify: `src/dllm_planners/bench/execute.py` (encode with the pair's prompt route; load the paired tokenizer through the tokenizer hook)
- Modify: `src/dllm_planners/bench/plan.py` (AR hours reported as `unmeasured` when there is no history; no invented estimate)
- Modify: `src/dllm_planners/metrics/broken_words.py` (`_SLUG_RE` accepts `ar`; `reference_kind` returns `None` for `paradigm == "autoregressive"` before any other check)
- Modify: `src/dllm_planners/analysis/report.py` (adds the AR control note to `provisional.notes`; `report_version` stays 1)
- Test: `tests/integration/test_bench_ar.py`, `tests/unit/test_broken_words_ar.py`, `tests/integration/test_report_ar.py`

**Interfaces:**
- Consumes: `RunConfig.pairs_with` and `ar_pair` (Task 3).
- Produces the spec cell form `{model: qwen3-0.6b-ar, pairs_with: qwen3-0.6b-mdlm, rate: {kind: autoregressive}, limit: 10}`. The rate has no values. The group must have exactly one seed; a spec with two seeds for an AR group is a `SpecError`, because greedy decoding ignores the seed.
- Produces the slug `ar` (plus the group tag, if any). The planner is `topk` with `k=1`.
- Produces `reference_kind(manifest) -> None` for AR, and `provisional.notes` gets one line when any cell is AR: `AR cells are a control: co-reveal is zero by construction (one token per forward), not a measured planner effect.`

**Steps:**
- [ ] **Step 1: Write the failing tests.**
  - `test_ar_group_requires_one_seed`: a two-seed AR group raises `SpecError`.
  - `test_ar_slug_and_config`: the cell slug is `ar`, `RunConfig.planner == "topk"`, `k == 1`, `pairs_with` resolved.
  - `test_reference_kind_none_for_ar`: a manifest with `paradigm: autoregressive` and `top-k` `k=1` returns `None`. Also `threshold tau=1.0` in an AR manifest returns `None` (the paradigm guard wins).
  - `test_slug_regex_accepts_ar`: the scorer's setting label parses `ar` and `ar-<tag>`.
  - `test_ar_spec_plan_score_aggregate` (fake loader from `tests/support/bench_fakes.py`): a spec with one AR cell and one `steps_fraction` dLLM cell passes `plan`, `score` and `aggregate`.
  - `test_paired_ar_group_no_reference`: the AR cell's paired row has `status == "no_reference"`, and the dLLM reference is never reassigned to it.
  - `test_ar_co_reveal_zero`: over the fake AR run, `co_revealed` is false for every token and `kept_tokens_per_reveal_fwd == 1.0`.
  - `test_report_ar_control_note`: the note line is present when an AR cell exists, absent otherwise.
- [ ] **Step 2: Run the tests to verify they fail.** `uv run pytest tests/integration/test_bench_ar.py tests/unit/test_broken_words_ar.py tests/integration/test_report_ar.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** as specified. `plan` never invents an hours estimate for an AR cell.
- [ ] **Step 4: Run the tests to verify they pass.** Same command, then `uv run pytest tests/integration/test_bench.py tests/unit/test_paired.py tests/integration/test_report.py -q` (existing behaviour unchanged). Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -m "feat(bench): autoregressive rate kind, AR never a paired reference"`

Human-run afterwards (not an agent step): a smoke spec `configs/experiments/h001-ar-smoke.yaml` with Qwen3-0.6B AR and Qwen2.5-1.5B AR on the same 10 prompts as `h001-smoke`. It needs the approved downloads and runs on the laptop.

---

### Task 5: API and viewer labels

**Files:**
- Modify: `src/dllm_planners/api/models.py` (`ExperimentModel.paradigm: str | None`)
- Modify: `src/dllm_planners/api/bench.py` (fill `paradigm` from the registry for each listed model)
- Regenerate: `web/openapi.json` (`uv run python scripts/export_openapi.py`) and the web types (`pnpm --dir web gen:types`)
- Modify: `web/src/lib/bench/highlight.ts` (a cell with `paradigm: autoregressive` has no co-reveal highlight; the legend says `0 por construcción`)
- Modify: `web/src/components/bench/PromptCompare.tsx` (renders the AR label and the note)
- Modify: the run viewer's model label (reads `manifest.model.paradigm`; shows `AR` for autoregressive runs)
- Test: `tests/integration/test_api_bench.py` (extend), `tests/integration/test_api_openapi_drift.py` (passes after regen), `web/src/lib/bench/highlight.test.ts` (extend), `web/src/lib/theme/label.test.ts` (new)

**Interfaces:**
- Consumes: the registry `paradigm` (Task 1), the report's AR control note (Task 4).
- Produces `ExperimentModel.paradigm: str | None`. The hue slot logic (`web/src/lib/theme/hues.ts`) is unchanged: AR models take a slot by sorted order, like any model.

**Steps:**
- [ ] **Step 1: Write the failing tests.**
  - `test_api_experiment_lists_paradigm`: the experiment listing carries `paradigm` for an AR model and `null` for an unknown key.
  - `test_highlight_skips_ar_cell`: for an AR cell, the co-reveal highlight is off and the label string is `AR`.
  - `test_ar_label_in_viewer`: a manifest with `paradigm: autoregressive` yields the label `AR`; any other paradigm yields the model key.
- [ ] **Step 2: Run the tests to verify they fail.** `uv run pytest tests/integration/test_api_bench.py -v` and `pnpm --dir web test`. Expected: FAIL.
- [ ] **Step 3: Implement**, then regenerate `web/openapi.json` and the types. Commit the regenerated files with the code, not separately.
- [ ] **Step 4: Run the tests to verify they pass.** `uv run pytest tests/integration/test_api_bench.py tests/integration/test_api_openapi_drift.py -v`, `pnpm --dir web test`, `pnpm --dir web lint`, `pnpm --dir web check:types`. Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -m "feat(api,web): AR paradigm in experiments and viewer labels"`

---

### Task 6: AR-only speed script

**Files:**
- Create: `src/dllm_planners/speed/__init__.py`, `src/dllm_planners/speed/ar.py` (pure functions)
- Create: `scripts/speed_ar.py` (argparse entry point)
- Test: `tests/unit/test_speed_stats.py`, `tests/integration/test_speed_ar_cpu.py`

**Interfaces:**
- Consumes: `harness_generation_config` and the AR loader (Task 2); the environment helpers in `trace/manifest.py` (GPU name, driver via `nvidia-smi`, versions).
- Produces `run_speed(model, tokenizer, prompts, *, pair, batch, max_new_tokens, fixed_length, warmup, repeats, sync: Callable[[], None]) -> dict` and `summarize_latencies(samples_s) -> {p50, p90, mean, n}`, `tokens_per_second(n_tokens, wall_s) -> float`, `batch_ladder(max_batch) -> list[int]` (powers of two).
- Output JSON keys: `scope` (always `"ar-only"`), `model`, `revision`, `pairs_with`, `batch`, `max_new_tokens`, `fixed_length`, `warmup`, `repeats`, `tokens_per_s`, `latency_s` (`p50`, `p90`), `peak_vram_gib` (or `null` on CPU), `oom_at_batch` (or `null`), `env` (`gpu`, `driver`, `compute_capability`, `cuda`, `torch`, `transformers`, `python`; `null` where absent).
- Output path: `runs/speed/<UTC timestamp>-<key>-b<batch>.json`. Never `results/`.

Design: the script times `model.generate` with the harness generation config (fixed-length mode uses `min_new_tokens = N` and `eos_token_id = None`). It does not time the trace loop, because the trace loop syncs CUDA at every forward. The model load happens before the timer starts.

**Steps:**
- [ ] **Step 1: Write the failing tests.**
  - `test_summarize_latencies`: p50 and p90 of `[1, 2, 3, 4, 5]` are 3 and 4.6 (linear interpolation).
  - `test_tokens_per_second`: 100 tokens in 4 seconds is 25.0.
  - `test_batch_ladder`: `batch_ladder(8) == [1, 2, 4, 8]`.
  - `test_speed_scope_ar_only`: `run_speed` on the tiny Qwen2 model returns `scope == "ar-only"`, and `env.cuda is None` on CPU.
  - `test_speed_refuses_dllm_key`: the CLI and `run_speed` reject `fast-dllm-v2-1.5b` with a message that names the AR keys.
  - `test_speed_sync_only_at_ends`: with a spy `sync`, `run_speed` calls it exactly twice per timed repeat (before and after), never inside the generate call.
  - `test_speed_oom_recorded`: a `generate` stub that raises `torch.cuda.OutOfMemoryError` at batch 4 records `oom_at_batch == 4` and does not crash.
- [ ] **Step 2: Run the tests to verify they fail.** `uv run pytest tests/unit/test_speed_stats.py tests/integration/test_speed_ar_cpu.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the pure functions, `run_speed` and the CLI. Warmup runs are excluded from every statistic.
- [ ] **Step 4: Run the tests to verify they pass.** Same command. Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -m "feat(speed): AR-only wall-clock script"`

Human-run afterwards (ask first, not an agent step): the L4 runs of the four AR models, with the dLLM comparison left for later (see Speed decision).

---

### Task 7: Docs and vault

**Files:**
- Modify: `ARCHITECTURE.md` (the codemap entry for `models/ar.py` and `speed/`, the paradigm table, the trace mapping)
- Modify: `AGENTS.md` (the speed command, the `autoregressive` rate kind)
- Modify: `README.md` and `README.en.md` (kept in sync)
- Modify: `tests/README.md` (the new test files in the right folders)
- Modify: `configs/README.md` (the rate kind and `pairs_with`), `scripts/README.md` (`speed_ar.py`)
- Modify: `vault/10-research/investigations/2026-10-27-ar-baselines-harness.md` (open questions answered or moved, with the decisions in this plan)
- Modify: `vault/50-maps/open-questions.md` (the AR questions still open)
- Test: `tests/unit/test_docs_ar.py` (grep check for the speed script and the rate kind in the docs)

**Steps:**
- [ ] **Step 1: Write the failing test.** `test_docs_mention_ar`: ARCHITECTURE, README.md and README.en.md mention `speed_ar.py` and `autoregressive`.
- [ ] **Step 2: Run the test to verify it fails.** Expected: FAIL.
- [ ] **Step 3: Update the docs.** Keep the Spanish README and the English README in sync. Update the research note's open questions with a link to this plan.
- [ ] **Step 4: Run the full suite.** `uv run pytest` (GPU tests excluded by default) and `uv run ruff check .`. Expected: PASS, with the gpu tests reported as deselected.
- [ ] **Step 5: Commit.** `git commit -m "docs: AR baselines in architecture, README and vault"`

## Task Dependencies and File Overlap

- Parallel-safe first: Task 1 (`configs/models.yaml`, `scripts/download_models.py`) and Task 2 (`models/ar.py`, `decoding/windows.py`).
- Then, in parallel: Task 3 (`runs/*`, `bench/spec.py` for the hash) and Task 6 (`speed/*`, `scripts/speed_ar.py`, no overlap).
- Serialize: Task 4 after Task 3 (both touch `bench/spec.py`); Task 5 after Task 4 (the report note and the API both read the registry and the report).
- Last: Task 7.
- Merge: one PR for the branch, after all tasks and the review.

## Speed decision

v1 is AR-only, labelled `"scope": "ar-only"`, and is not compared against dLLM wall clock. Reasons, from the code:
- The dLLM adapters exist only inside `decode()`. The loop syncs CUDA at every forward and every selection (`_timed` in `decoding/loop.py`) and records a step per forward. So the only dLLM wall time available is instrumented.
- Batch size is fixed at 1 in `DecodeState` and in every adapter (`decoding/types.py`), so the dLLM side cannot run a batch sweep at all.
- The official samplers are verbatim copies kept as test support, not as code under `src/`.

A dLLM untraced path needs a `timed=False` flag in the single loop (skip per-step sync and record building). That changes the shared loop, so it is later work with its own review. Until then the AR script must not be cited as a comparison with dLLM speed.

## Human-run steps (not agent steps)

- Downloads (approved, laptop): `qwen3-0.6b-ar`, `qwen2.5-1.5b-instruct-ar`.
- The smoke bench on the laptop after Task 4 (`h001-ar-smoke`).
- GPU tests: `uv run pytest -m gpu tests/gpu/test_parity_ar_gpu.py`, run by Ciro.
- The 7B and Llama downloads and all L4 speed runs: ask before each.

## Out of Scope (later work)

- vLLM and speculative decoding (option C and D in the research note).
- Batch > 1 in the trace loop (contract change).
- The dLLM untraced timing path (`timed=False`).
- Llama-3 tests against real weights (until access lands; the gpu test exists, skips without weights).
