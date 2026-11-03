# Tests

Run everything that is CPU-only with `uv run pytest` (the `gpu` marker is excluded by default in `pyproject.toml`).

## Layout

| Folder | Holds | Why |
|---|---|---|
| `unit/` | One piece in isolation: types, planners, windows and stop policy, word maps, registry, trace I/O, import smoke; the broken-word scorer (`test_broken_words.py`) and its aggregates on hand-built rows (`test_paired.py`: type-level rates and the paired contrast against the one-token-per-step reference). AR baselines: `test_ar_profile.py` (profiles, `pairs_with` rules), `test_ar_manifest.py` (effective decoding in the manifest, trace/0 validation), `test_ar_prompt_parity.py` (AR and dLLM prompt ids equal on the 50 dataset items; real tokenizers, skipped when not cached), `test_registry_ar.py` (pinned SHAs, pairs, Llama gated), `test_generation_config.py` (the explicit generation config and its leak), `test_windows_oneslot.py`, `test_check_env_ar.py`, `test_download_gated.py` (gated-model message on 401/403), `test_broken_words_ar.py` (an AR cell is never a reference), `test_cell_id_stability.py` (the committed h001 cell ids do not change), `test_speed_stats.py` and `test_speed_alignment.py` (speed statistics; prompt set taken from the bench cell). Bench spec: `test_bench_spec_topk_eos.py` (rate kind `topk` and `eos_suppress`: parsing, slugs, run and cell ids, the tag read back from the slug, the k-scaled fallback), `test_cell_id_stability_llada.py` (the h001-pilot LLaDA cell ids do not change). Analytic cost: `test_speed_arch.py` (dims and parameter counts from the stored configs in `unit/data/model_configs/`), `test_speed_cost.py`, `test_speed_flops_counter.py` (exact against `FlopCounterMode`, eager, tiny HF models), `test_speed_sample_cost.py`; `unit/data/` holds JSON fixtures only. `test_docs_ar.py` checks that the root docs mention the speed script and the `autoregressive` rate kind. | Fast, pinpoints the broken piece. |
| `integration/` | Pieces together on CPU with the fake adapter: full loop, block loop, full-diffusion blocks, `run_and_write`, `scripts/run.py`; the bench (`test_bench.py`: spec, plan, resumable run, `scripts/bench.py plan|status`), the bench run writer (`test_run_writer.py`: resume, partial samples, provenance sessions) and scoring (`test_score.py`: score, aggregate, export-annotation over hand-built runs); the result report (`test_report.py`: `report.json`, finalize after `bench.py run`); the read-only API (`test_api_routes.py`, `test_api_service.py`, `test_api_real_runs.py`, `test_api_openapi_drift.py` over `runs/` and the OpenAPI file; `test_api_bench.py`: experiments, reports and the stale-report checks, CSV fallback, invalid specs and orphan results, name containment, the prompts of an experiment with word rows null when unscored or stale, the metrics index). `test_api_routes.py` also checks the sample bundle's `sample_ids` (the viewer's sample selector). AR: `test_bench_ar.py` (the AR cell through the bench on a tiny random Qwen3: plan, run with the real `ARAdapter`, score, aggregate; co-reveal zero and `kept_tokens_per_reveal_fwd == 1.0` on the output), `test_report_ar.py` (the AR control note in `report.json`), `test_speed_ar_cpu.py` (the speed script's CLI path on CPU with a stub loader and encoder; it checks the protocol, not timing). `test_bench_topk_eos_plan.py` (`topk` and `eos_suppress` through `plan` and `scripts/bench.py plan`: per-model rejection and its wording, k above the window, the reserved `noeos` tag, the `eos_suppress=` note; LLaDA suppression on and off through `run`: two loads and their manifests' `begin_suppress_ids`). Analytic cost: `test_speed_cost_trace.py` (real AR and Fast-dLLM v2 adapter traces against `FlopCounterMode` and the DynamicCache writes and reads; v2 under SDPA MATH) and `test_speed_cost_canvas.py` (one canvas forward on the real LLaDA, Dream and Qwen3 MDLM code, SDPA MATH; skipped when not cached). `test_api_bench.py` and `test_api_routes.py` also check the `paradigm` field. | Catches wiring bugs unit tests cannot. |
| `oracle/` | The Fast-dLLM v2, Qwen3 MDLM, LLaDA (generic MDLM adapter, dLLM sampler as oracle) and Dream (verbatim `generation_utils.py` on a stub, plus the real remote code on a tiny random config) adapters plus the loop against verbatim copies of the official samplers (`generate()`, `MDLMSampler.sample`), on CPU stub models (Qwen3 MDLM with one block and with semi-autoregressive blocks); plus a guard that the copy of the dLLM code is unchanged. AR: `test_ar_tiny_parity.py` (the AR adapter and loop against `model.generate` on tiny random Qwen2, Qwen3 and Llama configs: same prompt ids, stop ids and greedy decoding; stop cases, length, NFE, the sentinel never fed, the generation-config leak with negative controls, and the prefill keeping only the last position's logits). GPU (human-run): `gpu/test_parity_ar_gpu.py`, real-weight parity and `test_qwen3_ar_no_think_block`. | Correctness check without weights. |
| `gpu/` | Parity with the official samplers on the real weights (Fast-dLLM v2 1.5B and 7B, Qwen3-0.6B MDLM, LLaDA-8B-Instruct, Dream-7B-Instruct; marker `gpu`). AR: `test_parity_ar_gpu.py` (the AR loop against `generate_greedy` on Qwen3-0.6B and Qwen2.5-1.5B-Instruct, 3 prompts each; skips without CUDA or the snapshots). **HUMAN-RUN: passed on Ciro's laptop on 2026-10-28 (3 test functions).** | Final proof; needs CUDA and the weights. |
| `support/` | Shared non-test code: `helpers.py`, `stub_v2_model.py`, `official_v2.py`, `stub_mdlm_model.py`, `official_mdlm.py`, `ties.py`, `bench_fakes.py` (bench loader hook, fake tokenizer and a dataset writer), `word_traces.py` (hand-built `result.json` and manifest dicts, validated against the trace schema, for the scorer), `tiny_ar.py` (tiny random Qwen2, Qwen3 and Llama models from `from_config`, for the AR tests; `tiny_ar_model(..., attn_implementation=, **overrides)`), `tiny_dims.py`, `cache_spy.py` (DynamicCache update/read spy), `tiny_remote.py` (tiny random models from pinned remote code, `code_revision` pinned). | Imported as `tests.support.<module>`. |

`conftest.py` loads `.env` (HF cache location) before torch or transformers are imported.

The web app's tests are not here: they are `node --test` files next to the pure modules, `web/src/**/*.test.ts`, run with `pnpm --dir web test` (for example `web/src/lib/bench/*.test.ts` for the Benchmarks pages, `web/src/lib/bench/prompt.test.ts` for the prompt view and `web/src/lib/runs/sampleNav.test.ts` for the sample selector, and `web/src/lib/theme/label.test.ts` for the AR mark).

## Running

```
uv run pytest                      # all CPU tests (unit, integration, oracle)
uv run pytest tests/unit           # one group
uv run pytest tests/oracle -x
uv run pytest -m gpu tests/gpu     # HUMAN-RUN: loads weights; ask before using the shared 4090
uv run pytest -m gpu tests/gpu/test_parity_ar_gpu.py -v -s -rsx   # HUMAN-RUN, AR parity on real weights: passed on Ciro's laptop 2026-10-28
```

HF cache: tokenizer-only tests (`unit/test_words_qwen.py`, and the AR prompt tests in `unit/test_ar_prompt_parity.py`) skip when the tokenizer is not cached; gpu tests skip without CUDA or weights. The AR prompt test for Llama (`test_llama_prompt_own_template`) skips while its tokenizer is not in the cache (it passed on 2026-10-31, with the tokenizer cached); the routing is covered with fake tokenizers.

## The oracle idea

`support/official_v2.py` is a verbatim transcription of the official Fast-dLLM v2 `generate()` (greedy, batch 1, no block cache). `oracle/` runs it and our adapter + loop on `support/stub_v2_model.py`, a deterministic stub whose logits depend on the cache contents and the fed tokens. A wrong window or cache length changes the output, so identical ids and identical forward-call counts mean the same algorithm. Never edit `official_v2.py` to make a test pass. The same holds for `support/official_mdlm.py`, a verbatim copy (Apache-2.0, dLLM commit `ca17675...`) of `MDLMSampler.sample` and its helpers, with lint and format turned off for that file; `oracle/test_official_mdlm_verbatim.py` checks its hash (and the upstream text when online). Its stub, `support/stub_mdlm_model.py`, computes the logits of every position from the whole sequence, and the oracle runs in fp32, fp16 and bf16 because equal half-precision confidences at the top-k boundary change which positions `torch.topk` keeps: the `top-k-schedule` rule resolves them like the sampler does.

## Where does a new test go?

1. Needs real weights or CUDA: `gpu/` (mark `gpu`).
2. Compares against the official loop: `oracle/`.
3. Uses several pieces together (loop, runner, CLI, files on disk): `integration/`.
4. Otherwise: `unit/`.
5. Shared helper or fake used by 2+ files: `support/`.

## Conventions

- TDD: write the failing test first.
- CPU tests never load pretrained weights; use `FakeAdapter`/`FakeTokenizer` or `StubV2Model`.
- Runs and traces go to `tmp_path`, never to `runs/`.
- Test files have unique names and every folder has an `__init__.py` (pytest default `prepend` import mode, so tests can import `tests.support`).
