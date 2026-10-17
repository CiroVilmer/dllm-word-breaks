# scripts/

Thin command-line entry points (run with `uv run python scripts/<name>.py`). Logic lives in
`src/dllm_planners/`; scripts only parse arguments, call the library and write outputs.

## Run layout (gitignored `runs/`)

```
runs/<run_id>/
├── config.yaml     # resolved config of the run
├── manifest.json   # commit SHA, model revision SHA, seeds, versions, timings
├── trace.*         # per-step trace (versioned, append-only)
└── results.*       # per-example outputs and metrics
```

Only small aggregates derived from runs are committed, under `results/`.
