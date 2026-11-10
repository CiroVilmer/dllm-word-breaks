# Table 43: decoder validation, global batch and peak memory (checkpoint 0)

Measured on the L4 VM (NVIDIA L4, 22.0 GiB visible), bf16, commit 8b3b75a, branch cv/exp-comparison-cp0, 2026-11-09. Not reviewed by a human. Pass or fail is copied by hand from each test's pytest summary line (logs under `jobs/<name>/log` for the GPU tests). Check (d) is a measured agreement, not pass or fail.

| Check | What it compares | Evidence | Result |
|---|---|---|---|
| (a) official rule | batched decoder, threshold, vs the official `batch_sample` token for token | CPU `tests/oracle/test_batch_loop_vs_official.py`: 44 passed, 0 failed, 0 skipped. GPU `tests/gpu/test_batch_v2_gpu.py` (job `gputest-batch-v2`): 2 passed, 0 failed, 0 skipped (batched vs official `batch_sample`; planner path vs vectorized threshold path, keep) | pass |
| (b) batch 1, cache off | batched decoder at B = 1, sub-block cache off, vs the harness loop (top-k, threshold, word arms) | CPU `tests/integration/test_batch_trace_identity.py`: 104 passed, 0 failed, 0 skipped | pass |
| (c) one token per step | every arm equals `co-reveal` at one token per step | CPU `tests/integration/test_arms_check_c.py`: 18 passed, 0 failed, 0 skipped | pass |
| (d) global batch vs batch 1, cache on | τ = 0.9, sub-block cache on, keep; MGSM pilot items shared by both smoke files (48 per language) | `tables/check-d-es.json`, `tables/check-d-en.json` | es 4/48 identical (0.083), median first differing token 30; en 14/48 identical (0.292), median 39 |
| (d) diagnostic, cache off | same, with `--no-block-cache` on both sides | `tables/check-d-nocache-es.json`, `tables/check-d-nocache-en.json` | es 8/48 identical (0.167), median 29.5; en 16/48 identical (0.333), median 65 |

Other GPU tests of step 1 (not checks (a)-(c), listed for completeness):

| Test | Job | Passed | Failed | Skipped |
|---|---|---|---|---|
| `env DLLM_PARITY_MODEL=fast-dllm-v2-7b ... tests/gpu/test_parity_gpu.py` (v2 7B vs official generate) | `gputest-parity-v2` | 15 | 0 | 0 |
| `tests/gpu/test_parity_llada_gpu.py` (LLaDA-8B vs official sampler) | `gputest-parity-llada` | 14 | 0 | 0 |
| `tests/gpu/test_ar_generate_gpu.py` (Qwen2.5-7B `generate_batch` vs `generate_greedy`) | `gputest-ar-generate` | 1 | 0 | 1 (Llama case: "llama-3-8b-instruct-ar snapshot not in the local HF cache", expected) |

Global batch and peak memory (from `tables/memory.md`, written by `scripts/smoke_ratio.py memory`): 16 longest IFEval prompts (es and en together), stop suppressed, 1280 new tokens.

| Side | Model | Batch | OOM | Reached cap | Peak allocated GiB | Peak reserved GiB |
|---|---|---|---|---|---|---|
| dLLM (sub-block cache on) | fast-dllm-v2-7b | 16 | no | yes | 16.51 | 21.75 |
| AR | qwen2.5-7b-instruct-ar | 16 | no | yes | 16.23 | 17.04 |

Global batch: **16** (both fit at batch 16). The v2 peak reserved memory (21.75 GiB) is close to the 22.0 GiB the L4 exposes; no pilot cell ran out of memory.
