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

## Run layout (gitignored `runs/`)

```
runs/<run_id>/
├── config.yaml     # resolved config of the run
├── manifest.json   # commit SHA, model revision SHA, seeds, versions, timings
├── trace.*         # per-step trace (versioned, append-only)
└── results.*       # per-example outputs and metrics
```

Only small aggregates derived from runs are committed, under `results/`.
