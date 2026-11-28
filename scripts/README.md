# scripts/

Thin command-line entry points (run with `uv run python scripts/<name>.py`). Logic lives in
`src/dllm_planners/`; scripts only parse arguments, call the library and write outputs.

## Local setup

1. `uv sync`, then copy `.env.example` to `.env` (gitignored) and set `HF_HOME` to a fast local,
   non-OneDrive folder. The scripts load `.env` themselves.
2. Download weights (no model is loaded; revisions come from `configs/models.yaml`):

   ```
   uv run python scripts/download_models.py fast-dllm-v2-1.5b qwen3-0.6b-mdlm
   ```

3. Check the environment (OS, torch/transformers, GPU, dtype, which snapshots are present):

   ```
   uv run python scripts/check_env.py
   ```

4. Run one forward pass of a model on the GPU (loads weights, prints logits shape, peak VRAM, time):

   ```
   uv run python scripts/check_env.py --forward fast-dllm-v2-1.5b
   uv run python scripts/check_env.py --forward qwen3-0.6b-mdlm
   ```

5. Decode one prompt and write a trace (loads weights on the GPU):

   ```
   uv run python scripts/run.py --model fast-dllm-v2-1.5b --prompt "Hola" --chat --planner threshold --tau 0.9 --max-new-tokens 64
   ```

   `--planner threshold` takes `--tau`, `--planner topk` takes `--k`; `--prompt-file` replaces
   `--prompt`; `--max-new-tokens` is a multiple of 32 for Fast-dLLM v2 and at least 1 for
   `qwen3-0.6b-mdlm`, which also takes `--planner topk --steps N` (official step schedule, instead of
   `--k`), for example `--model qwen3-0.6b-mdlm --chat --planner topk --steps 128 --max-new-tokens 128`.
   `qwen3-0.6b-mdlm` also takes `--block-size N` (default 32, the dLLM authors' chat recipe): blocks of
   `N` tokens decoded left to right, the `--steps` schedule restarting in each block
   (`ceil(steps / blocks)` per block, no divisibility needed). A single block (`N >= --max-new-tokens`)
   fills the tail with `<|endoftext|>`. With `--planner threshold` or `--planner topk --k` the blocks
   only restrict the candidates to the current block; `--tau` and `--k` apply per step unchanged.
   The run goes to `runs/<run_id>/` (see below);
   a colliding run id gets a `-2`, `-3`, ... suffix. Needs CUDA.

6. GPU tests (load weights on the GPU; excluded from the default `uv run pytest`). Human-run only,
   ask first because the GPU is shared:

   ```
   uv run pytest -m gpu tests/gpu
   ```

7. Read-only trace API for the viewer in `web/`: bound to `127.0.0.1`, one process, reads `runs/`,
   loads no model and needs no GPU. The web app reaches it through the Next.js rewrite `/api/:path*`.
   Options: `--runs-dir PATH`, `--port N` (default 8000).

   ```
   uv run python scripts/serve.py
   ```

8. After any change to an API route or to a response model, regenerate the OpenAPI document
   (`web/openapi.json`; no server, no GPU), then the web types with `pnpm --dir web gen:types`:

   ```
   uv run python scripts/export_openapi.py
   ```

9. AR wall clock: `speed_ar.py` (GPU, human-run; run once on Ciro's laptop on 2026-10-28 for `qwen3-0.6b-ar`, batch 1 to 8; not run on L4). It times `model.generate` for one
   autoregressive model and never a dLLM (every output says `"scope": "ar-only"`). The prompts, the
   `max_new_tokens` and the dtype come from the paired bench cell in the spec (default
   `configs/experiments/h001-smoke.yaml`); the stop ids come from the registry pair. Ask before a run on
   the shared GPU; the L4 is the planned machine.

   ```
   uv run python scripts/speed_ar.py --model qwen3-0.6b-ar --pairs-with qwen3-0.6b-mdlm --max-batch 8 --warmup 2 --repeats 3
   ```

   `--spec PATH` picks another bench spec. `--limit N`, `--max-new-tokens N` and `--dtype` override the
   bench values, and each override that differs is printed as a warning and recorded in the output.
   `--fixed-length` forces exactly N new tokens. `--max-batch` sweeps batch 1, 2, 4, ... up to that value
   and stops at the first OOM. `--warmup` and `--repeats` set the warmup generates and the timed
   repeats (defaults 2 and 3); `--seed` (default 0) and `--out-dir` (default `runs/speed/`) are the
   other options. Each batch size writes `runs/speed/<UTC>-<model>-b<batch>.json` (gitignored; nothing
   goes to `results/`). Before quoting a number, read `scope`, `bench_alignment` (`matches_bench`),
   `latency_unit` and `tokens_per_s_definition` in the file.

   The AR run path, `scripts/run.py`, takes the same `--pairs-with` (optional when the model has one pair)
   and rejects `--tau`, `--k`, `--steps` and `--block-size` for an AR model: it decodes one token per forward.

10. Benchmark datasets (no GPU, no weights): `build_benchmarks.py` downloads the frozen revisions
    of MGSM, IFEval / IFEval_es, MMLU-ProX-Lite and FLORES+ (gated: needs an HF token with access)
    and writes the datasets, their splits and `<name>-v1.meta.json` under `datasets/`
    (`datasets/README.md`). FLORES+ text goes to the gitignored `datasets/gated/`.

    ```
    uv run python scripts/build_benchmarks.py build [NAME ...] [--offline]   # write the files
    uv run python scripts/build_benchmarks.py build --check                 # verify the recorded sha256
    uv run python scripts/build_benchmarks.py lengths [NAME ...] [--json PATH]   # prompt tokens per model
    ```

    `lengths` loads tokenizers only and reports median / p95 / max prompt tokens with the chat
    template, per model x benchmark x language, and the items whose prompt + cap exceed the context.

11. Broken words v2 and contrasts (no GPU, no weights):

    ```
    uv run python scripts/fetch_dictionaries.py [--lang LANG ...]   # Hunspell dictionaries into .cache/ (sha256-checked); no --lang = every language of broken_words@2 (es, en, de, fr, ru, sw, te; bn has none)
    uv run python scripts/broken_words_floor.py [--model KEY]   # clean-text false-positive floor of v1/v2 on MGSM; tokenizer only
    uv run python scripts/broken_words_probes.py [--spec <spec.yaml> --runs-dir DIR]   # v2 smoke probes: synthetic truncations, enclitics, empty-text pieces
    uv run python scripts/time_contrasts.py   # CPU wall clock of analysis.contrasts.bootstrap_contrast on synthetic data; writes nothing
    uv run python scripts/fetch_lid.py   # fastText lid.176.bin for language_fidelity@1 into .cache/ (sha256-checked)
    uv run python scripts/fetch_languagetool.py   # LanguageTool 6.8 for grammar@1 into .cache/ (sha256 + stamp); running it needs Java >= 17
    uv run python scripts/language_metrics_smoke.py [--no-grammar] [--no-requested]   # sanity check on prompts + hand-made strings
    ```

    `bench.py score|aggregate --metric language_fidelity@1|grammar@1` are opt-in (no export-annotation for them). `bench.py rows <spec.yaml>` writes the per-item rows `results/<exp>/items.csv`.

## Run layout (gitignored `runs/`)

```
runs/<run_id>/
├── manifest.json                  # schema trace/0: git SHA + dirty, model revision, dtype, planner, versions
└── samples/<sample_id>/
    ├── steps.jsonl                # one line per forward (prefill, decode, commit)
    └── result.json                # per-token table (reveal forward, confidence, word ids) and totals
```

Only small aggregates derived from runs are committed, under `results/`.
