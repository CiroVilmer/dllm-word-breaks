# Tests

Run everything that is CPU-only with `uv run pytest` (the `gpu` marker is excluded by default in `pyproject.toml`).

## Layout

| Folder | Holds | Why |
|---|---|---|
| `unit/` | One piece in isolation: types, planners, windows and stop policy, word maps, registry, trace I/O, import smoke; the broken-word scorer (`test_broken_words.py`) and its aggregates on hand-built rows (`test_paired.py`: type-level rates and the paired contrast against the one-token-per-step reference). | Fast, pinpoints the broken piece. |
| `integration/` | Pieces together on CPU with the fake adapter: full loop, block loop, full-diffusion blocks, `run_and_write`, `scripts/run.py`; the bench (`test_bench.py`: spec, plan, resumable run, `scripts/bench.py plan|status`), the bench run writer (`test_run_writer.py`: resume, partial samples, provenance sessions) and scoring (`test_score.py`: score, aggregate, export-annotation over hand-built runs); the result report (`test_report.py`: `report.json`, finalize after `bench.py run`); the read-only API (`test_api_routes.py`, `test_api_service.py`, `test_api_real_runs.py`, `test_api_openapi_drift.py` over `runs/` and the OpenAPI file; `test_api_bench.py`: experiments, reports and the stale-report checks, CSV fallback, invalid specs and orphan results, name containment, the prompts of an experiment with word rows null when unscored or stale, the metrics index). `test_api_routes.py` also checks the sample bundle's `sample_ids` (the viewer's sample selector). | Catches wiring bugs unit tests cannot. |
| `oracle/` | The Fast-dLLM v2, Qwen3 MDLM, LLaDA (generic MDLM adapter, dLLM sampler as oracle) and Dream (verbatim `generation_utils.py` on a stub, plus the real remote code on a tiny random config) adapters plus the loop against verbatim copies of the official samplers (`generate()`, `MDLMSampler.sample`), on CPU stub models (Qwen3 MDLM with one block and with semi-autoregressive blocks); plus a guard that the copy of the dLLM code is unchanged. | Correctness check without weights. |
| `gpu/` | Parity with the official samplers on the real weights (Fast-dLLM v2 1.5B and 7B, Qwen3-0.6B MDLM, LLaDA-8B-Instruct, Dream-7B-Instruct; marker `gpu`). | Final proof; needs CUDA and the weights. |
| `support/` | Shared non-test code: `helpers.py`, `stub_v2_model.py`, `official_v2.py`, `stub_mdlm_model.py`, `official_mdlm.py`, `ties.py`, `bench_fakes.py` (bench loader hook, fake tokenizer and a dataset writer), `word_traces.py` (hand-built `result.json` and manifest dicts, validated against the trace schema, for the scorer). | Imported as `tests.support.<module>`. |

`conftest.py` loads `.env` (HF cache location) before torch or transformers are imported.

The web app's tests are not here: they are `node --test` files next to the pure modules, `web/src/**/*.test.ts`, run with `pnpm --dir web test` (for example `web/src/lib/bench/*.test.ts` for the Benchmarks pages, `web/src/lib/bench/prompt.test.ts` for the prompt view and `web/src/lib/runs/sampleNav.test.ts` for the sample selector).

## Running

```
uv run pytest                      # all CPU tests (unit, integration, oracle)
uv run pytest tests/unit           # one group
uv run pytest tests/oracle -x
uv run pytest -m gpu tests/gpu     # HUMAN-RUN: loads weights; ask before using the shared 4090
```

HF cache: tokenizer-only tests (`unit/test_words_qwen.py`) skip when the tokenizer is not cached; gpu tests skip without CUDA or weights.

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
