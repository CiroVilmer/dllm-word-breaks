# configs/

Plain YAML experiment configs (loaded into dataclasses; no Hydra). One file per experiment
setup: model, planner (count rule x grouping rule), block size, cache mode, dataset, seed.
A run copies its resolved config to `runs/<run_id>/config.yaml`.

## `models.yaml`: autoregressive entries

The AR baselines are registry entries with `paradigm: autoregressive` and `mask_token_id: null`.
Each lists the dLLMs it is the control for under `pairs`, and per pair its `stop_ids` and its
`prompt` route (`dllm-ids`: the paired dLLM's rendered prompt ids; `own-template`: the AR tokenizer's
template). Nothing is inferred from the model name. `gated: true` marks Llama, which needs approved
access before `scripts/download_models.py` can fetch it.

## Experiment specs (`experiments/<exp>.yaml`)

A spec lists cell groups. Each group is a model with a `rate`, and the rate kind decides how it
expands:

| Rate kind | Values | Meaning |
|---|---|---|
| `threshold` | `tau: [...]` | `--planner threshold --tau t` (Fast-dLLM v2) |
| `steps_fraction` | `values: [...]` | the official step schedule, `--planner topk --steps max_new / v`; `v` divides `max_new_tokens` |
| `autoregressive` | none (extra keys are an error) | an AR baseline: `top-k` with k = 1, one token per forward, run slug `ar` |

An AR group has these rules:

- `pairs_with` names the dLLM it controls. It is optional when the model has one pair.
- Exactly one seed (greedy decoding ignores the seed). Set `seeds: [0]` on the group when the spec default has more than one seed.
- It is never the paired reference of a dLLM group, and no dLLM cell is paired against it.

```yaml
  - model: qwen3-0.6b-ar
    pairs_with: qwen3-0.6b-mdlm
    rate: {kind: autoregressive}
    limit: 10
```

Check a spec without loading a model (lists the cells, the hours estimate and the problems):

```
uv run python scripts/bench.py plan configs/experiments/<exp>.yaml
```

An AR cell with no finished run has no measured speed: `plan` marks it `unmeasured` and leaves its
hours out of the total. `configs/experiments/h001-smoke.yaml` has no AR cell yet; the AR smoke spec is
not written (see `vault/55-runbooks/runbook-ar-baselines.md`).
