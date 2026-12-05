# Nemotron 3B Spanish Fine-Tuning (M1 vs M2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train two LoRA adapters on Nemotron-Labs-Diffusion-3B by Spanish self-distillation from its AR mode:
- **M1:** the standard NLD diffusion loss.
- **M2:** a PARD-aligned prefix-distillation loss.

Then evaluate M0 (the base model), M1 and M2 with the existing bench and an autonomous worker.

**Architecture:** The adapter is a PEFT LoRA that is on only in bidirectional forwards. It is toggled inside the existing `diffusion_mode` context manager, which every Nemotron forward already goes through. A scoped force-off override takes precedence over that toggle.

Training uses two passes per micro-batch:
- **Pass A** (no grad, adapter off, causal) gives the prefix KV cache and the AR teacher logits.
- **Pass B** (grad, adapter on) denoises each response block on a canvas built exactly like the inference canvas. It attends only to the cache cropped to the positions before that block, and it backpropagates per block, without stock gradient checkpointing.

The loss reduction is defined over one optimizer update. Training data come from an AR-mode bench run over a custom prompt JSONL, then a filter step. Evaluation reuses `bench.py`, `items.csv` joined with `result.json`, and `analysis/contrasts.py`.

**Tech Stack:** Python 3.11-3.12, torch 2.9.1, transformers 4.57.6, `peft` (new), the NLD remote code at revision `0d51902d`, pytest, and uv.

**Spec:** `vault/10-research/investigations/2026-12-01-nemotron-spanish-finetune-design.md`. It is in Spanish, and is cited below as §N. It was approved by Ciro and revised after two Codex reviews; the second review covered this plan and the design. Research is in `vault/10-research/investigations/2026-12-01-nemotron-spanish-finetune-research.md`, and the scope change in `vault/40-decisions/ADR-0016-training-in-scope.md`.

## Global Constraints

- **Repo rules.** Follow `AGENTS.md`:
  - seed everything and record the seed;
  - NFE is counted in the loop;
  - every run writes a manifest, and so does every data-generation and training run (git SHA, dirty flag, data sha256, seed, config, versions, machine);
  - label claims `[medido]`, `[fuente]` or `[hipótesis]`;
  - no AI co-author trailers.
- **Branch and review.** Work on `cv/feat-ft-es`. Shared contracts change (the model registry, the decode path and cell identity), so this goes through one PR with a human review. Run `codex-review` before the PR.
- **Dependencies.** Add `peft` (approved). Nothing else without asking.
- **Versions.** Keep `torch==2.9.1` and `transformers==4.57.6` in the repo environment. A separate training-only environment is allowed only if S1 shows training fails on 4.57.6 (§9).
- **GPU work is human-run, and the human asks before each job.** Evaluation for results runs on the GCP L4. Training may run on the L4 or on the lab RTX 4090 `labo-s004-12`.
- **Model:** `nvidia/Nemotron-Labs-Diffusion-3B` at revision `0d51902da1f8869f83413ce642fab402fa5641e0`. Mask id 100, EOS/stop id 11, block size 32.
- **LoRA:** r = 32, α = 64, dropout 0. Targets are `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`. Scope is `bidirectional`.
- **Registry field:** `adapter: {path, fingerprint, scope}`, plus `adapter_of: nemotron-labs-diffusion-3b`. The fingerprint is the sha256 over the `adapter_model.safetensors` bytes plus the canonical JSON of `adapter_config.json`.
- **Optimizer:**
  - AdamW, LR 1e-4 with a single common fallback to 5e-5 (rule in S1), cosine schedule with 3% warmup over the run's horizon in optimizer updates;
  - effective batch of 32 sequences, max 1024 tokens (prompt + target), 3 epochs, bf16, fp32 loss reductions;
  - **no stock gradient checkpointing**, because transformers' checkpoint layer sets `past_key_values=None` in training (`modeling_layers.py` L60-93).
- **Arms and randomness:** one seed (0) per arm. Both arms share the LoRA init, the data order and the random-mask draws. Draws come from per-block generators keyed by (seed, epoch, example id, block, stream), with streams `mask`, `branch` and `frontier`.
- **M1:** one t ~ U(0,1) per sequence, p = (1 − 1e-3)·t + 1e-3, i.i.d. masks on block positions 1-31 within the loss mask. L_M1 = Σ CE/p over the update's masked positions, divided by the update's masked count.
- **M2:**
  - ρ = 0.5 (the probability that a block is in the random branch);
  - PARD-state frontier f uniform in {1..31};
  - active set A = f..j*, where j* is the first position whose student argmax ≠ the **saved** target;
  - per-block loss = mean_A LK-hybrid (top-200 union, temperature 3.0, η = 0.5) + Σ_A CE / #(A with the saved target in the union), where CE := 0 if there is none;
  - L_M2 = (n_r·L_rand + n_p·L_pard)/(n_r + n_p) over the update, and 0 if n_r + n_p = 0 (§5.3).
- **Canvas:**
  - the stored target is padded with EOS;
  - in the student input, position 0 is visible and **every slot after the first EOS is a mask token**;
  - the loss mask excludes position 0 and the slots after the first EOS;
  - the first real EOS is supervised unless it is position 0.
- **Data:**
  - `Danielbrdz/gsm8k-ES` aligned to the `openai/gsm8k` train split, plus 5,000 `MBZUAI/Bactrian-X` `es` prompts (seed 0);
  - 5% validation, split by duplicate group;
  - pilot of 1,200 train + 100 val prompts from disjoint groups;
  - generation with `nemotron-labs-diffusion-3b-ar`, greedy, 512 new tokens, batch 32 padded.
- **Banned overlap:**
  - all 250 MGSM questions per language (es and en, raw from the pinned `juletxara/mgsm`);
  - the raw FLORES+ dev and devtest sentences (es and en).
- **Filters, in this order:**
  1. `too_long` (stored prompt + output > 1024);
  2. `capped` (no terminal EOS 11; never append one). A genuine EOS generated exactly at token 512 is accepted;
  3. `empty`;
  4. `not_spanish` (output, both sources);
  5. `wrong_answer` (math).
- **Evaluation:**
  - PARD = `threshold-prefix` τ 0.9, engine `batched`, batch 32 padded;
  - MGSM-es and MGSM-en in **separate** specs, and every Spanish cell over the same population;
  - MGSM 512 tokens with the `final_answer` extractor;
  - E5: FLORES+ en→es, 256 tokens, the `flores_extract` extractor;
  - E2: τ ∈ {0.7, 0.8, 0.95}; D2: `conf_scale` ∈ {1.15, 1.3};
  - E7: checkpoints at 25/50/75% of the horizon;
  - quality margin δ = 0.05 (proportion; shown as 5 pp).
- **Worker** `ft-es`, checkpoints 1 (core), 2 (E5) and 3 (E2), each behind its own `HUMAN_APPROVED`.
- **Never commit** adapters, training data, `runs/` or audit keys. New gitignored paths: `artifacts/` and `datasets/ft-es/`.

## Review Focus

Input classes and failure modes that no task's main tests cover, most likely first. Each line names the test added to the owning task.

1. **The student sees the answer through a side channel:** cache, EOS padding, or a train-mode cache drop. It must see exactly what the inference decoder sees. Tests: Task 6, `test_student_matches_harness_partial_block_canvas` and `test_prefix_change_moves_student_logits_in_train_mode`.
2. **A changed adapter under an existing model key** → a new cell identity; never reuse a completed run. Test: Task 1, `test_cell_id_changes_with_adapter_weights_or_alpha`.
3. **SIGTERM (the lab's 07:00 cut) mid gradient accumulation, off the save cadence** → resume equals the uninterrupted run with the same horizon. Test: Task 7, `test_resume_after_sigterm_off_cadence_mid_accumulation`.
4. **Micro-batch partition** → the same gradient for the same 32 examples, however they are split. Test: Task 5, `test_update_gradient_is_partition_invariant`.
5. **An output that hit the cap, or a prompt + output over 1024 tokens, even with a correct number** → rejected, never truncated, no EOS appended. Tests: Task 4, `test_filter_rejects_capped_math` and `test_filter_drops_too_long_before_eos_handling`.

---

### Task 1: Adapter loading, the bidirectional-only toggle, force-off, and adapter identity

**Files:**
- Create: `src/dllm_planners/models/nemotron_lora.py`
- Modify:
  - `src/dllm_planners/models/nemotron.py` (`load_nemotron` L43-53; `diffusion_mode` L56-72)
  - `src/dllm_planners/models/registry.py` (L14-23)
  - every literal profile and registry lookup that must resolve an adapter key to its base profile, keeping the adapter key for loading, grouping and provenance: `runs/profiles.py` (near L606-611), `bench/spec.py` L287-292, `bench/plan.py` L156, `runs/config.py` L336, `bench/execute.py` L172 and L837
  - `bench/spec.py` `make_cell_id` (L675-710): add `adapter_fingerprint` and `adapter_scope` when the entry has an adapter, omitted otherwise
  - `trace/manifest.py` (model block, L135-139)
  - `pyproject.toml` and `uv.lock` (`uv add peft`)
  - `.gitignore`
- Test:
  - `tests/unit/test_nemotron_lora.py`
  - `tests/oracle/test_nemotron_tiny_lora.py` (uses `tests/support/tiny_remote.py`; skips when the remote code is not cached)

**Interfaces:**
- Produces:
  - `ADAPTER_SCOPE = "bidirectional"`, and `class AdapterError(ValueError)`.
  - `adapter_fingerprint(adapter_dir: Path) -> str`: sha256 over the safetensors bytes plus the canonical (sorted-key) JSON of `adapter_config.json`.
  - `attach_adapter(model, adapter: Mapping[str, str], *, root: Path) -> nn.Module`.
    - It fails closed on a missing dir, a missing file, a fingerprint mismatch, or a registry entry that has `adapter_of` but no complete `adapter` block.
    - For keys of this experiment (`*-ft-*`), `step.json` is required.
    - It loads with `PeftModel.from_pretrained` and returns `.get_base_model()`, which keeps the injected layers.
    - It sets `model._dllm_adapter = {"path", "fingerprint", "scope", "step"}`, where `step` is read from `step.json` next to the adapter, if present.
  - `set_adapter_enabled(model, enabled: bool) -> None`. It sets `_disable_adapters = not enabled` on every LoRA layer.
  - `adapter_forced_off(model)` is a context manager. While it is active, `diffusion_mode` never enables the adapter. It nests and restores.
  - `adapter_info(model) -> dict | None`.
  - `resolve_base(key: str) -> str`.
  - **`diffusion_mode(model, on)`:** when an adapter is attached and no force-off is active, the adapter is enabled iff `on`; the state is restored on exit. Models without an adapter are untouched.
  - **Manifest:** `manifest["model"]["adapter"] = {"path", "fingerprint", "scope", "step"}`.
  - **`verify_adapter_entry(key, *, root) -> None`.** It recomputes the on-disk fingerprint and compares it with the registry. The bench calls it in `plan` and in `execute`, **before** skipping a completed adapter cell (`bench/execute.py:550-557`), so files changed under an unchanged registry entry are refused.

- [ ] **Step 1: Write the failing unit tests.**

```python
def test_set_adapter_enabled_flips_flags():
def test_diffusion_mode_toggles_adapter_only_when_attached():   # enabled in True, disabled in False, restored; untouched without adapter
def test_forced_off_beats_diffusion_mode():                     # inside adapter_forced_off, diffusion_mode(m, True) leaves it disabled
def test_attach_adapter_rejects_fingerprint_mismatch(tmp_path): # AdapterError("fingerprint")
def test_attach_adapter_rejects_missing_path(tmp_path):
def test_fingerprint_covers_config(tmp_path):                   # same weights, different lora_alpha in adapter_config.json -> different fingerprint
def test_resolve_base_uses_adapter_of():
def test_cell_id_changes_with_adapter_weights_or_alpha():       # Review Focus 2
def test_completed_cell_refused_when_files_change_on_disk(tmp_path):  # registry untouched, lora_alpha edited on disk -> plan/execute refuse before the skip
def test_adapter_of_without_adapter_block_is_rejected():
def test_base_model_cell_ids_unchanged():                       # cell ids of configs/experiments/nemo-a-mgsm.yaml identical before/after
def test_manifest_records_adapter_fingerprint_and_step():
```

- [ ] **Step 2: Run them to verify they fail.** Run `uv run pytest tests/unit/test_nemotron_lora.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Run `uv add peft`, write `nemotron_lora.py`, the `diffusion_mode` hook and the force-off, `resolve_base` at every lookup listed above, the cell-id fields and the manifest. Add `artifacts/` and `datasets/ft-es/` to `.gitignore`.
- [ ] **Step 4: Write the tiny-model oracle tests** (fp32 CPU, a tiny NLD, LoRA r = 4 on the 7 targets, nonzero random B):

```python
def test_lora_runs_only_in_bidirectional_forwards():    # X3: hooks on lora_A count calls only in forward_window/denoise, zero in prefill, commit and AR (incl. encoder+head paths)
def test_forced_off_gives_zero_lora_calls_and_base_tokens():
def test_nonzero_lora_leaves_ar_mode_unchanged():
def test_save_reload_roundtrip_through_peft_wrapper(tmp_path):  # save_pretrained via the PEFT wrapper, reload on a fresh tiny base -> identical denoise logits
```

- [ ] **Step 5: Run the tests.** Run `uv run pytest tests/unit/test_nemotron_lora.py tests/oracle/test_nemotron_tiny_lora.py tests/unit/test_nemotron_mode.py -v`. Expected: PASS.
- [ ] **Step 6: Commit** with `feat(models): PEFT adapter for Nemotron, bidirectional-only, with force-off and fingerprinted identity`.

### Task 2: Confidence scale for PARD (D2), and a bench execution test with adapters

**Files:**
- Modify:
  - `models/nemotron.py` (`block_view` L81-115, `NemotronAdapter`)
  - `models/nemotron_batch.py` (`decode_batch_nemotron` L177-190; pass `conf_scale` **per call**)
  - `bench/execute.py` (pass the cell's `conf_scale` into each batched decode call, not the loader)
  - `runs/config.py` (`RunConfig`)
  - `bench/spec.py` (`CELL_KEYS`, `OMIT_WHEN_DEFAULT`, slug)
  - `bench/plan.py` (reject `conf_scale` unless `resolve_base(model) == "nemotron-labs-diffusion-3b"`)
- Test:
  - `tests/unit/test_conf_scale.py`
  - `tests/integration/test_bench_ft_adapter_tiny.py` (production bench path, tiny model)

**Interfaces:**
- Produces:
  - `block_view(..., conf_scale: float = 1.0)`. `x0` is the argmax of the raw logits. `conf`, `top_p` and `entropy` come from `softmax(conf_scale * logits)`. Forced reveals are unchanged.
  - `decode_batch_nemotron(..., conf_scale: float = 1.0)`.
  - `RunConfig.conf_scale: float | None = None`, which is added to `OMIT_WHEN_DEFAULT`.
  - Spec cell key `conf_scale: <float>`. The slug marker is `-cs<value>`.

- [ ] **Step 1: Write the failing tests.**

```python
def test_conf_scale_keeps_argmax_and_scales_conf():
def test_conf_scale_none_keeps_existing_cell_ids():
def test_spec_conf_scale_slug_and_plan_rejects_fast_dllm_v2():
# integration, tiny model through bench.execute with a registry fixture holding M0, a nonzero-adapter key, and two D2 cells:
def test_bench_runs_adapter_weights_and_records_fingerprint():   # LoRA hook calls > 0 for the adapter cell, 0 for M0; manifest fingerprint present
def test_bench_d2_cells_use_their_own_scale():                   # two cells in one loader group: recorded conf == softmax(s*logits) gather for s=1.15 and 1.3; argmax identical
```

- [ ] **Step 2: Run them to verify they fail.** Run `uv run pytest tests/unit/test_conf_scale.py tests/integration/test_bench_ft_adapter_tiny.py -v`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests.** Run them again, plus `tests/oracle/test_nemotron_tiny_batch.py`. Expected: PASS, and the existing batch oracle is unchanged.
- [ ] **Step 5: Commit** with `feat(decoding): per-cell conf_scale for Nemotron PARD; bench test with adapters`.

### Task 3: Training prompt set and leakage screens

**Files:**
- Create:
  - `src/dllm_planners/training/__init__.py`
  - `src/dllm_planners/training/prompts.py`
  - `scripts/ft_data.py` (subcommand `prompts`)
- Test: `tests/unit/test_ft_prompts.py`

**Interfaces:**
- Consumes:
  - `DatasetItem` (`data/schema.py:18-31`);
  - `get_identifier` (`metrics/lid.py:101`);
  - the raw sources at pinned revisions: `juletxara/mgsm` (all 250 test questions, es and en, the revision in `data/benchmarks.py` `REVISIONS`) and FLORES+ dev and devtest (es and en, from the gated HF cache, as `data/benchmarks.py` loads them).
- Produces:
  - **Revision pins:** `REVISIONS` for `Danielbrdz/gsm8k-ES`, `openai/gsm8k` and `MBZUAI/Bactrian-X`, pinned at implementation time.
  - `MathRow(idx, q_es, a_es, q_en, a_en)`, and `align_gsm8k(es_rows, en_rows) -> list[MathRow]`.
  - `screen_math(row, *, identifier, max_chars=1200, max_ratio=2.0) -> str | None`. Reasons, checked in this order:
    - `answer_mismatch`;
    - `numbers_mismatch`;
    - `embedded_solution`: `####`, `<<`, `>>`, or solution prose matching `SOLUTION_RE`, a frozen regex over Spanish and English answer cues such as "la respuesta es", "respuesta:", "solución:" or "the answer is";
    - `too_long`;
    - `not_spanish`.
  - `bactrian_prompt(instruction, inp) -> str`.
  - `screen_general(text, *, identifier, banned, max_chars=2000) -> str | None`, with reasons `too_long`, `not_spanish` and `overlap_eval`.
  - `banned_ngrams(mgsm_questions: Iterable[str], flores_sentences: Iterable[str], n=8) -> set[tuple[str, ...]]`.
  - `norm_words(text)` and `ngrams(words, n=8)`.
  - `dedup_groups(texts) -> list[int]`, and `split_by_group(ids, groups, *, val_frac=0.05, seed=0) -> dict[str, str]`.
  - **Outputs:**
    - `datasets/ft-es/prompts-v1.jsonl`, as `DatasetItem` lines: `chat: true`, `lang: "es"`, `answer` (math gold), `tags: [source, split]`, ids `gsm-<idx>` and `bx-<idx>`;
    - `prompts-v1.counts.json`;
    - with `--pilot`: `prompts-pilot-v1.jsonl`, holding 1,200 train and 100 val prompts from disjoint groups, proportional by source.

- [ ] **Step 1: Write the failing tests.**

```python
def test_align_and_screen_math_reasons():            # one fixture per reason, clean row -> None
def test_embedded_solution_catches_prose():          # "...¿Cuántos? La respuesta es 12" -> "embedded_solution"
def test_overlap_eval_uses_every_banned_split():     # fixture overlapping only the MGSM pilot split, then only FLORES+ dev -> both "overlap_eval"
def test_dedup_then_split_keeps_groups_together_and_is_seeded():
def test_pilot_train_and_val_groups_are_disjoint():
def test_prompts_written_as_valid_dataset_items(tmp_path):
```

- [ ] **Step 2: Run them to verify they fail.** Run `uv run pytest tests/unit/test_ft_prompts.py -v`.
- [ ] **Step 3: Implement** `prompts.py` and `ft_data.py prompts --out datasets/ft-es/prompts-v1.jsonl [--pilot]`. Load `.env` first.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** with `feat(training): Spanish prompt set with full-split leakage and malformed-row screens`.

### Task 4: Generation specs, filter and extractor audit

**Files:**
- Create:
  - `configs/experiments/ft-es-gen.yaml` and `ft-es-gen-pilot.yaml`;
  - `src/dllm_planners/training/filter.py`.
- Modify: `scripts/ft_data.py` (subcommands `filter` and `audit`)
- Test: `tests/unit/test_ft_filter.py`

**Interfaces:**
- Consumes:
  - `runs/<run_id>/samples/<id>/result.json` (`SampleResult`: `prompt_ids`, `output_ids`, `output_text`, `stopped_by`). The output ids include the first stop token (`decoding/stop.py:44-49`). The prompt ids come from `encode_prompt` with `add_special_tokens=False` (`runs/config.py:305-310`);
  - `final_answer`, `same_number` and `strip_stop`;
  - the fastText identifier.
- Produces:
  - **Specs:** `dataset: datasets/ft-es/prompts-v1.jsonl` (the pilot spec uses `prompts-pilot-v1.jsonl`), `max_new_tokens: 512`, `seeds: [0]`, and one cell: `model: nemotron-labs-diffusion-3b-ar`, `rate: {kind: autoregressive, engine: batched, batch: [32]}`. They run with `--no-report`.
  - `TrainExample(id, split, source, prompt_ids: list[int], target_ids: list[int])`. The `prompt_ids` are copied verbatim from `result.json`, and `target_ids` = `output_ids` up to and including the first 11.
  - `filter_run(run_dir, items, *, identifier, eos_id=11, max_len=1024) -> FilterResult(kept, rejected, counts)`. It applies the Global Constraints order exactly, and counts by source and reason.
  - `write_train(examples, out_dir, *, tag="v1")` writes `train-<tag>.jsonl` and `val-<tag>.jsonl` (by split), each with a sha256 sidecar. `read_train(path)` reads either one. The val file is the frozen input of D2b and of the fixed validation.
  - `export_audit(kept, rejected, *, n=50, seed=0, out_dir)`: a blinded `sheet.csv` and a separate `key.csv`, for math only.

- [ ] **Step 1: Write the failing tests.** Use `result.json` files written through the harness's own serializer (`trace/sample.py`), so the format is real.

```python
def test_filter_keeps_correct_math_ending_in_eos():
def test_filter_rejects_capped_math():                     # Review Focus 5
def test_filter_accepts_genuine_eos_at_token_512():        # stopped_by stop_token at length 512 -> kept (other filters permitting); length stop without EOS at 512 -> capped
def test_filter_drops_too_long_before_eos_handling():      # Review Focus 5: counted as too_long even if also capped
def test_filter_requires_spanish_output_for_math_and_general():
def test_prompt_ids_copied_verbatim():
def test_audit_sheet_is_blinded(tmp_path):
```

- [ ] **Step 2: Run them to verify they fail.** Run `uv run pytest tests/unit/test_ft_filter.py -v`.
- [ ] **Step 3: Implement.** Write `filter.py`, `ft_data.py filter|audit` and both specs. Then check that `uv run python scripts/bench.py plan configs/experiments/ft-es-gen-pilot.yaml --check-prompts` accepts the pilot spec.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** with `feat(training): AR self-distillation generation specs, ordered filter and blinded audit`.

### Task 5: Canvas, draws, and losses reduced over an optimizer update

**Files:**
- Create:
  - `src/dllm_planners/training/layout.py`
  - `src/dllm_planners/training/masks.py`
  - `src/dllm_planners/training/losses.py`
- Test: `tests/unit/test_ft_losses.py`

**Interfaces:**
- Consumes: `TrainExample` (Task 4).
- Produces:
  - `Batch`, with these fields:
    - `example_ids`;
    - `input_ids: [B, P+T]` (left-padded prompt + EOS-padded target, for pass A);
    - `keep`, `position_ids`, `prompt_len: int`, `n_blocks: int`;
    - `target: [B, nb, 32]`;
    - `canvas: [B, nb, 32]` (target with every slot after the first EOS set to mask id 100);
    - `loss_ok: [B, nb, 32]` (False at position 0 and after the first EOS; True at the first EOS unless it is position 0).
  - `pack_batch(examples, *, pad_id, eos_id=11, mask_id=100, block=32) -> Batch`.
  - `block_generator(seed, epoch, example_id, block, stream) -> torch.Generator`, with `stream` ∈ {`mask`, `branch`, `frontier`}.
  - `Draws(random_mask: [B, nb, 32], p_mask: [B], is_pard: [B, nb], frontier: [B, nb], pard_mask: [B, nb, 32])`.
  - `draw(batch, *, arm, seed, epoch, rho=0.5) -> Draws`.
    - For M1, `is_pard` is all False.
    - The random masks are identical in both arms for the same (example, epoch, block).
  - `UpdateCounts(n_masked_rand: int, n_rand_blocks: int, n_pard_blocks: int)`, and `count_update(batches, draws_list) -> UpdateCounts`. It is computable before any forward, because A is non-empty iff f falls inside `loss_ok`.
  - `block_terms(student_logits [B, 32, V], teacher_logits [B, 32, V], batch, draws, b) -> BlockTerms(rand_ce_sum [B], pard_loss [B], pard_active [B], argmax_agree [B])`. Everything is in fp32. `teacher_logits[:, k]` is the AR logit at absolute position P + 32·b + k − 1.
  - `lk_hybrid(teacher, student, *, k=200, temp=3.0, eta=0.5)` and `ce_on_union(teacher, student, targets, *, k=200) -> (ce, in_union)`. CE is against the **saved** targets, and is 0 when `in_union` is all False.
  - `block_contribution(terms, counts, arm) -> Tensor`. Summing it over every block of every micro-batch in an update gives exactly L_M1 or L_M2 (Global Constraints):

```
M1:  Σ rand_ce_sum / n_masked_rand
M2:  rand_ce_sum · n_rand_blocks / ((n_rand_blocks + n_pard_blocks) · n_masked_rand)  +  pard_loss / (n_rand_blocks + n_pard_blocks)
     (each term 0 when its denominator is 0)
```

- [ ] **Step 1: Write the failing tests.**

```python
def test_canvas_masks_every_slot_after_first_eos():      # target keeps EOS padding; canvas has mask id there; loss_ok False there, True at first EOS
def test_first_eos_at_position_zero_is_not_supervised():
def test_random_masks_identical_across_arms():
def test_pard_mask_is_suffix_from_frontier_within_loss_ok():
def test_first_error_and_active_set():
def test_ce_uses_saved_targets_and_zero_when_none_in_union():   # LK term kept
def test_lk_hybrid_zero_when_equal_and_positive_otherwise():
def test_update_gradient_is_partition_invariant():       # Review Focus 4: logits as leaf tensors; 32 examples as 1x32, 4x8, 8x4 micro-batches -> same gradient (atol 1e-6)
def test_m2_all_empty_is_zero_not_nan():
```

- [ ] **Step 2: Run them to verify they fail.** Run `uv run pytest tests/unit/test_ft_losses.py -v`.
- [ ] **Step 3: Implement** the three modules.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** with `feat(training): inference-faithful canvas, keyed draws, update-level M1/M2 losses`.

### Task 6: Teacher and student passes, in train mode, without leakage

**Files:**
- Create: `src/dllm_planners/training/passes.py`
- Test: `tests/oracle/test_ft_passes_tiny.py` (tiny NLD, fp32 CPU, LoRA r = 4; **model in `train()` mode** for the student tests)

**Interfaces:**
- Consumes:
  - `Batch` (Task 5);
  - `diffusion_mode` (Task 1);
  - `padded_attention` (`nemotron_attention.py:149-174`), with a key mask covering the prefix plus all 32 block slots, as in `nemotron_attention.py:108-113`;
  - `DynamicCache`.
- Produces:
  - `assert_no_stock_checkpointing(model) -> None`. It raises if `model.is_gradient_checkpointing` is set, or if any layer has `gradient_checkpointing=True`.
  - `TeacherOut(cache, ar_logits: [B, T, V])`, and `teacher_pass(model, batch) -> TeacherOut`. It runs in `torch.no_grad()`, with `model.eval()` restored afterwards, `diffusion_mode(model, False)`, causal, `use_cache=True`. It asserts that the cache length equals P + T.
  - `cropped_cache(cache, length) -> DynamicCache`, which never mutates its input.
  - `student_block(model, batch, teacher, b, block_input) -> [B, 32, V]`:
    - `block_input` is `batch.canvas[:, b]` with the arm's masked positions set to 100;
    - it runs under `diffusion_mode(model, True)`, with the cache `cropped_cache(teacher.cache, P + 32·b)` and `use_cache=False`;
    - it uses the row-local position ids and the padded key mask.

- [ ] **Step 1: Write the failing tests.**

```python
def test_student_logits_ignore_current_and_future_clean_tokens():   # X4
def test_prefix_change_moves_student_logits_in_train_mode():        # Review Focus 1: a student that ignored the prefix would fail
def test_student_matches_harness_partial_block_canvas():           # Review Focus 1: same logits as nemotron_batch's denoise forward on its real noisy canvas (left-padded row, partial last block) before EOS
def test_teacher_index_alignment():
def test_teacher_pass_ignores_lora_and_fills_cache():
def test_only_lora_params_get_gradients():
def test_stock_checkpointing_is_refused():
```

- [ ] **Step 2: Run them to verify they fail.** Run `uv run pytest tests/oracle/test_ft_passes_tiny.py -v`.
- [ ] **Step 3: Implement** `passes.py`.
- [ ] **Step 4: Run the tests.** Expected: PASS. If the remote code is not cached, the tests skip, and running them becomes a gate in S1.
- [ ] **Step 5: Commit** with `feat(training): teacher and student passes matching the inference canvas`.

### Task 7: Trainer, atomic snapshots, resume, and the CLI

**Files:**
- Create:
  - `src/dllm_planners/training/trainer.py`
  - `scripts/ft_train.py`
- Test: `tests/oracle/test_ft_trainer_tiny.py`

**Interfaces:**
- Consumes: Tasks 1, 4, 5 and 6, and `build_manifest` (`trace/manifest.py:111-159`).
- Produces:
  - `TrainConfig`, with these fields:
    - `arm`, `data`, `out_dir`;
    - `lr=1e-4`, `warmup_frac=0.03`, `epochs=3`, `max_steps: int | None = None` (when set, **the horizon** in optimizer updates);
    - `micro_batch=4`, `effective_batch=32`, `max_len=1024`;
    - `rho=0.5`, `topk=200`, `lk_temp=3.0`, `eta=0.5`;
    - `lora_r=32`, `lora_alpha=64`, `seed=0`;
    - `ckpt_fracs=(0.25, 0.5, 0.75, 1.0)`, `save_every=50`, `val_every=100`, `val_max=256`;
    - `stop_at: str | None = None` (HH:MM, a graceful stop before the lab cut).
  - **Horizon:** H = `max_steps`, or else `epochs × ceil(n_train / effective_batch)`. The scheduler, warmup and checkpoint fractions all derive from H. Data cycles when H exceeds one pass.
  - `train(cfg) -> TrainSummary(steps, horizon, final_ckpt, val_fixed_start, val_fixed_end, diverged, nonfinite)`.
  - **Update loop:** compute `UpdateCounts` for the whole update first, then backprop each block's `block_contribution` with the teacher cache as a constant.
  - **Validation:** step 0, every `val_every` updates, and the final update. The fixed-support measure is full-vocabulary CE on fixed seeded masked positions of the val examples, identical for both arms. Each validation also records M2's native loss and the mean active-prefix length.
  - **Snapshot.** Each one goes to a new, uniquely named directory `out_dir/state/snap-<step>-<n>/`. It is published by atomically replacing the small file `out_dir/state/LATEST` with `os.replace`, which then names that directory. A directory is never renamed over a populated one, and older snapshots are pruned only after `LATEST` points to the new one. A snapshot holds:
    - the trainable adapter;
    - the optimizer;
    - the scheduler, with H;
    - the completed step;
    - the sampler epoch, permutation and cursor;
    - the data sha256;
    - the CPU, CUDA, numpy and python RNG states.

    It is written every `save_every` updates, and on SIGTERM or at `stop_at` at the next micro-batch boundary. In that case the trainer drops the partial accumulation and saves the state captured at the start of the current update (the last completed step), then exits with code 3.
  - **`--resume`:** reload with `PeftModel.from_pretrained(..., is_trainable=True)` and restore everything else.
  - **Checkpoints:** `ckpt-p25`, `ckpt-p50`, `ckpt-p75` and `ckpt-p100`, saved through the PEFT wrapper, with `step.json`.
  - **Other files:** `manifest.json`, and `log.jsonl` with loss, l_rand, l_pard, the supervised tokens per branch, lr, tokens/s, elapsed_s, peak memory and `teacher_agree`.
  - **Failure flags:** `nonfinite` on a NaN or inf loss or gradient, with an immediate stop. `diverged` when `val_fixed_end > val_fixed_start`.
  - **CLI:** `ft_train.py --arm m1|m2 --data PATH --out DIR [--lr F] [--max-steps N] [--micro-batch N] [--stop-at HH:MM] [--resume]`.

- [ ] **Step 1: Write the failing tests** (tiny NLD, fp32, CPU):

```python
def test_m1_and_m2_share_init_order_and_random_masks():
def test_horizon_drives_schedule_and_checkpoint_fractions():   # max_steps=8 -> ckpt-p25 at step 2, warmup/cosine over 8
def test_resume_matches_uninterrupted_same_horizon():
def test_resume_after_sigterm_off_cadence_mid_accumulation():  # Review Focus 3: save_every=2, periodic snapshot at 2, SIGTERM at update 5 micro-batch 2 -> final weights == uninterrupted
def test_interrupted_publication_keeps_previous_snapshot():     # crash after writing snap dir but before LATEST replace -> resume uses the previous snapshot
def test_resume_loads_adapter_trainable():
def test_fixed_validation_identical_across_arms_at_step_zero():
def test_nonfinite_stops_immediately():
def test_manifest_has_data_sha_seed_horizon_and_regime():
```

- [ ] **Step 2: Run them to verify they fail.** Run `uv run pytest tests/oracle/test_ft_trainer_tiny.py -v`.
- [ ] **Step 3: Implement** `trainer.py` and `ft_train.py`, loading `.env` first.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** with `feat(training): LoRA trainer with update-level loss, atomic resumable snapshots and horizon-based schedule`.

### Task 8: GPU acceptance tests

**Files:**
- Create: `tests/gpu/test_ft_adapter_gpu.py` (`pytestmark = pytest.mark.gpu`)

**Interfaces:**
- Consumes: Tasks 1, 2 and 6. It tests a random nonzero LoRA (r = 32) by default, for S1, or the trained artifacts named in the env var `FT_ADAPTER_KEYS` (comma-separated registry keys).
  - With `FT_REQUIRE_KEYS=1`, a missing or empty `FT_ADAPTER_KEYS` is a test failure, not a fallback.
  - With `FT_RECORD=<path>`, the module writes a JSON listing each key, its loaded fingerprint and step, and the X1/X2 outcomes.

- [ ] **Step 1: Write the tests.**

```python
def test_x1_ar_mode_identical_with_adapter():         # 32 distinct MGSM prompts: B=1 (first 16) and one real B=32 batch
def test_x2_pard_identical_when_forced_off():         # adapter_forced_off for the whole decode; LoRA hooks see zero calls
def test_x4_no_leak_and_prefix_sensitivity_bf16():    # Task 6 checks on real weights, train mode
def test_reload_roundtrip_on_fresh_base():
def test_adapter_changes_pard_when_enabled():
```

- [ ] **Step 2: Collect them only.** Run `uv run pytest tests/gpu/test_ft_adapter_gpu.py --collect-only -q -m gpu`. Expected: 5 tests. They run in S1, and again with `FT_ADAPTER_KEYS` set to the final adapters before evaluation.
- [ ] **Step 3: Commit** with `test(gpu): adapter identity, force-off, leak and reload acceptance tests`.

### Task 9: Mechanism diagnostics (D1, D2b)

**Files:**
- Create:
  - `src/dllm_planners/analysis/commit_diag.py`
  - `scripts/ft_diagnostics.py`
- Test: `tests/unit/test_commit_diag.py`

**Interfaces:**
- Consumes: the run directories, joined by sample id:
  - `result.json`;
  - the serialized step records: `role`, `block`, `chosen` (absolute positions, prompt included), `tok`, `why` (an array aligned with `chosen`), `conf` and `cand`. Read the on-disk names from `runner.py` `RunWriter`;
  - the dataset records.
- Produces:
  - `commits(steps, prompt_len, output_ids) -> list[Commit(block, frontier, positions, tokens, reasons, frontier_conf)]`. Positions are made output-relative by subtracting `prompt_len`. A commit is truncated at the first EOS of `output_ids`. `frontier` is the first masked position of the block at that step, relative to the block.
  - `commit_stats(commits) -> CommitStats(n_decode_steps, mean_commit_len, forced_leftmost_rate, frontier_freq: dict[int, float])`. The forced-leftmost rate is the fraction of commits whose reasons contain `forced_leftmost`.
  - `ar_agreement(commits, ar_argmax) -> AgreeStats(frac_disagree, mean_ar_prefix, by_frontier: {"f1": ..., "later": ...})`.
  - **CLI:**
    - `ft_diagnostics.py commits --runs RUN... --out CSV [--ar-teacher]`. `--ar-teacher` runs one causal pass of the base model per output, on a GPU.
    - `ft_diagnostics.py argmax-compare --a KEY --b KEY --data VAL.jsonl --n-blocks N --seed S --out CSV` (D2b, GPU). It builds fixed seeded PARD-state canvases from the validation examples and reports the fraction of masked positions where the argmax of a and b differ. It refuses a `VAL.jsonl` whose sha256 differs from the one in the training manifest.
    - `ft_diagnostics.py timing --spec SPEC --models KEY... --out CSV` (GPU). For each model it loads once, runs one untimed warm-up batch, then times every frozen batch of the spec's Spanish population (same composition for every model). It records one elapsed time and sample count per batch.

- [ ] **Step 1: Write the failing tests.** Synthetic steps, plus one trace produced through the harness on the stub Nemotron model and serialized by `RunWriter`.

```python
def test_commits_are_output_relative_and_cut_at_eos():
def test_forced_leftmost_from_reason_array():
def test_frontier_frequencies_and_conf():
def test_ar_agreement_split_f1_vs_later():
def test_reads_a_real_serialized_trace(tmp_path):
def test_timing_runs_one_untimed_warmup_and_same_batches_per_model():   # fake loader/decoder: batch ids identical across models, warmup not recorded
```

- [ ] **Step 2: Run them to verify they fail.** Run `uv run pytest tests/unit/test_commit_diag.py -v`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** with `feat(analysis): PARD commit diagnostics (D1) and argmax comparison (D2b)`.

### Task 10: Result tables, the Q2 verdict, and the audits

**Files:**
- Create:
  - `src/dllm_planners/scoring/flores_extract.py`, moved from `reports/experiment_2_nemotron/checkpoint_1/flores_extract.py`, with a re-export shim left at the old path;
  - `src/dllm_planners/analysis/ft_es.py`;
  - `scripts/ft_report.py`.
- Test: `tests/unit/test_ft_es_report.py`

**Interfaces:**
- Consumes:
  - `items.csv` rows, **joined** to `result.json`, dataset records and the adapter metadata by run and item id;
  - `bootstrap_contrast`, `difference` and `mean_metric`, with 10,000 resamples and seed 0.
- Produces:
  - `side_by_side(rows, models, metrics) -> list[dict]` and `differences(rows, pairs, metrics) -> list[dict]`. The differences include the accuracy discordance in both directions and the paired denominators.
  - `q2_verdict(tpf_ci, acc_ci, delta=0.05) -> str`. The value is one of `more_tpf_quality_within_margin`, `more_tpf_quality_loss_not_ruled_out`, `no_tpf_difference`, `less_tpf` or `undefined`. A CI with a NaN or missing bound gives `undefined`.
  - `empty_output_sensitivity(rows) -> list[dict]`: per arm, the empty count and an all-item content-tokens / total-NFE metric where an empty output counts 0, with paired CIs.
  - `agreement(joined_base, joined_other) -> dict`: same extracted answer, and identical `output_ids`.
  - `export_eval_audit(joined, a, b, *, n_concordant=20, seed=0, out_dir)`. It writes a blinded sheet with every discordant item and 20 seeded concordant ones, a separate key, and the inclusion probabilities.
  - `audit_corrected_difference(labels, inclusion) -> tuple[float, tuple[float, float]]`: a stratum-weighted estimate whose CI includes the audit sampling uncertainty.
  - `flores_rescore(joined) -> list[dict]`: corpus chrF++ and broken words recomputed on the extracted span, following `reports/experiment_2_nemotron/checkpoint_1/flores_rescore.py:175-206`, plus the cap hits.
  - **Tables:** E7 paired differences against M0 per checkpoint, with tokens seen; D2 operating points; E2 curves over overlapping tokens per forward only.
  - **CLI:** `ft_report.py --items ITEMS.csv... --runs-dir runs --out-dir DIR [--audit-out DIR] [--audit-labels SHEET.csv --audit-key KEY.csv]`. With the labels, it requires labels for both strata, and reports the human-corrected paired difference, its interval and the resulting Q2 verdict next to the automatic one.

- [ ] **Step 1: Write the failing tests.**

```python
def test_q2_verdict_end_to_end_from_rows():   # positive TPF CI; acc lower bound -0.05 -> within margin; -0.06 -> loss not ruled out; undefined CI -> "undefined"
def test_differences_report_discordance_both_ways_and_denominators():
def test_empty_output_sensitivity_counts_zero():
def test_agreement_uses_output_ids():
def test_eval_audit_blinded_with_inclusion_probabilities(tmp_path):
def test_audit_corrected_difference_weights_strata():
def test_flores_rescore_matches_checkpoint1_helper_on_fixture():
def test_flores_extract_shim_still_importable():
```

- [ ] **Step 2: Run them to verify they fail.** Run `uv run pytest tests/unit/test_ft_es_report.py -v`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** with `feat(analysis): ft-es tables, Q2 verdict in proportions, audits and FLORES rescoring`.

### Task 11: Evaluation specs, registry entries and the `ft-es` worker

**Files:**
- Modify:
  - `configs/models.yaml`: 8 adapter keys, `nemotron-labs-diffusion-3b-ft-m1`, `-ft-m2`, `-ft-m1-p25`, `-p50`, `-p75` and the same for `m2`. Each has `adapter_of`, `path: artifacts/ft-es/<arm>/ckpt-pNN`, `fingerprint: HUMAN-FILL` and `scope: bidirectional`.
  - `specs/comparison_experiment/worker/experiments.sh`: a new `ft-es)` case, and `results/ft-es` added to `WORKER_GPU_ROOTS`.
  - `job.sh`: allowlist `ft_diagnostics` and `ft_report`.
- Create:
  - `configs/experiments/ft-es-c1-mgsm-es.yaml`, `langs: [es]`, one population for: M0, M1 and M2 at τ 0.9, the six E7 checkpoint keys, and M1 with `conf_scale` 1.15 and 1.3;
  - `ft-es-c1-mgsm-en.yaml`, `langs: [en]`: M0, M1 and M2;
  - `ft-es-c2-flores.yaml`: en→es, `max_new_tokens: 256`, M0, M1 and M2;
  - `ft-es-c3-tau.yaml`, `langs: [es]`: M0, M1 and M2 at τ 0.7, 0.8 and 0.95;
  - `specs/ft_es_experiment/preregistration.md`: Q1-Q6, Pr1-Pr7, D1/D2/D2b, `HUMAN-FILL` for Ciro's and Juan's predictions and the fingerprints;
  - `specs/ft_es_experiment/worker/{prompt.md,agent.json,settings.json}`, following `specs/nemotron_experiment/worker/`.
- Test:
  - `tests/unit/test_ft_es_specs.py`
  - `tests/unit/test_worker_scripts.py` (extend)

**Interfaces:**
- Produces the experiment `ft-es`:
  - `EXP_CHECKPOINTS="1 2 3"`;
  - `EXP_FIRST_GATE=results/ft-es/smoke/HUMAN_APPROVED`, and `HUMAN_APPROVED` between checkpoints;
  - `EXP_SCRIPTS='bench|check_env|ft_diagnostics|ft_report'`, `EXP_GPU_SCRIPTS=" check_env ft_diagnostics "`;
  - `EXP_GPU_TESTS=test_ft_adapter_gpu`;
  - `EXP_FILLED` lists the preregistration, the prompt, `configs/models.yaml` and the c1 specs.
  - **Checkpoint 1,** in this order:
    1. the exact allowlisted command `FT_REQUIRE_KEYS=1 FT_ADAPTER_KEYS=nemotron-labs-diffusion-3b-ft-m1,nemotron-labs-diffusion-3b-ft-m2 FT_RECORD=results/ft-es/checkpoint-1/adapter_acceptance.json uv run pytest -m gpu tests/gpu/test_ft_adapter_gpu.py`, added to `job.sh`. The checkpoint stops if it fails;
    2. the two c1 specs;
    3. `bench.py score --metric broken_words@2` and `bench.py rows` for each;
    4. `ft_diagnostics commits --ar-teacher`, `argmax-compare` (on the transferred `datasets/ft-es/val-v1.jsonl`) and `timing`;
    5. `ft_report`.
  - **Checkpoint 2:** E5, then score and rows, then `ft_report`. **Checkpoint 3:** E2, the same way.
  - `exp_required_files` for checkpoint 1 lists the eight adapter directories and `datasets/ft-es/val-v1.jsonl`, so a clean L4 checkout fails fast if any is missing.
  - For E5, verify that `langs: [es]` selects the en→es items; if not, use the direction field.

- [ ] **Step 1: Write the failing tests.**

```python
def test_ft_es_specs_validate():                   # load_spec + plan validation, adapter keys resolve
def test_spanish_cells_share_one_population():     # c1-mgsm-es and c3-tau: identical item ids and batch composition at B=32
def test_ft_es_flores_spec_is_en_to_es_256():
def test_worker_refuses_ft_es_with_human_fill_and_has_three_gates():
```

- [ ] **Step 2: Run them to verify they fail.** Run `uv run pytest tests/unit/test_ft_es_specs.py tests/unit/test_worker_scripts.py -v`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit** with `feat(bench): ft-es evaluation specs, fingerprinted adapter keys and three-gate worker`.

### Task 12: Docs and the full check

**Files:**
- Modify:
  - `ARCHITECTURE.md`: `training/`, the adapter invariant (bidirectional-only, force-off, fingerprint in the cell id), `conf_scale`, and no stock checkpointing;
  - `README.md` and `README.en.md`, kept in sync;
  - `AGENTS.md`, Commands section (PR).

- [ ] **Step 1: Write the docs.** Use the exact commands from Tasks 3, 4, 7, 9 and 10, each marked "GPU: human-run, ask first" where it applies.
- [ ] **Step 2: Run the full suite once.** Run `uv run pytest`, `uv run ruff check .` and `uv run ruff format --check .`. Expected: pass.
- [ ] **Step 3: Commit** with `docs: training workflow for the ft-es experiment`. Then run `codex-review` and open the PR.

---

## Stages after the code (human-run; ask before every GPU job)

- **S1. Smoke on pilot data** (lab 4090 or L4).
  1. Run `ft_data.py prompts --pilot`, then `bench.py run configs/experiments/ft-es-gen-pilot.yaml --no-report` (~0.7 L4-h), then `ft_data.py filter`. Assert that both pilot splits survive.
  2. Run `pytest -m gpu tests/gpu/test_ft_adapter_gpu.py`, plus `tests/oracle/test_ft_passes_tiny.py` if it skipped earlier.
  3. **Throughput and resume smoke:** peak memory through backward and the optimizer step, and tokens/s per arm at `--micro-batch` 4 (lower it if needed). Kill a run off the save cadence mid-accumulation, resume it, and compare against an uninterrupted run with the same `--max-steps`.
  4. **If per-block backward runs out of memory at micro-batch 1,** stop. Adding cache-preserving recomputation is a new task.
  5. **LR decision:**
     - If fewer than 800 pilot train examples survive, top up from disjoint train groups first.
     - Set the horizon to H = ⌈3 × retained / 32⌉ and record the realized exposure.
     - Run both arms with `--max-steps H --lr 1e-4`. A `nonfinite` stops immediately.
     - If either arm reports `diverged`, both rerun at 5e-5, once. If that also fails, stop and ask Ciro.
  6. Recompute §10 against the USD 35.
  7. Write `vault/30-experiments/<date>-ft-es-smoke.md`.
- **S2. Data.**
  1. Run the full `ft-es-gen.yaml`, then `filter`.
  2. Run `audit` (a human labels `sheet.csv`).
  3. Freeze `train-v1.jsonl` by its sha256.
- **S3. Training.** M1 and M2 from scratch, with the same frozen initial adapter and a fresh optimizer, scheduler and cursor, the LR chosen in S1, and `--stop-at 06:45` on weekdays at the lab, then `--resume`.
  - Copy `artifacts/ft-es/` and the frozen `datasets/ft-es/val-v1.jsonl` (with its sha256) to the L4, compute the fingerprints, fill `configs/models.yaml`, and remove the `HUMAN-FILL` markers.
  - On a clean L4 checkout, run `bench.py plan` for every ft-es spec to confirm all inputs resolve.
  - Ciro and Juan write their predictions before S3 starts.
- **S4. Worker checkpoint 1** on the L4 (`WORKER_EXPERIMENT=ft-es`), after `results/ft-es/smoke/HUMAN_APPROVED`.
- **S5. Spanish PDF report,** with models side by side and difference columns. A human labels the audit sheet (both strata: every discordant pair and the 20 sampled concordant ones), and `ft_report --audit-labels ... --audit-key ...` adds the corrected Q2.
- **S6. Worker checkpoints 2 (E5) and 3 (E2),** each after its own `HUMAN_APPROVED`.
