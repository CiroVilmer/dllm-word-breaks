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
| `threshold` | `tau: [...]` | `--planner threshold --tau t` (Fast-dLLM v2; `engine: batched` also for Nemotron diffusion) |
| `topk` | `k: [...]` | `--planner topk --k k`: a fixed k tokens per step (count rule `top-k`), slug `k<k>`; `plan` rejects a k above the model's window |
| `threshold-prefix` | `tau: [...]` | `--planner threshold-prefix --tau t`: the PARD count rule with co-reveal grouping, slug `ptau<tau>`; `engine: batched` (Fast-dLLM v2 and Nemotron diffusion) |
| `steps_fraction` | `values: [...]` | the official step schedule, `--planner topk --steps max_new / v`; `v` divides `max_new_tokens` (Qwen3, LLaDA, Dream) |
| `autoregressive` | none (extra keys are an error) | an AR baseline: `top-k` with k = 1, one token per forward, run slug `ar`; `engine: hf-generate` or `batched` adds batch cells |

The authoritative list of keys is the parser in `src/dllm_planners/bench/spec.py` (`TOP_KEYS`,
`CELL_KEYS`, `RATE_KEYS`). The main ones:

- Top level: `name`, `description`, `dataset`, `max_new_tokens`, `seeds`, `dtype`, `cells`, `langs`.
  `name`, `dataset`, `max_new_tokens`, `seeds` and `cells` are required. `langs` restricts the
  dataset to some of its languages and enters the cell id only when present.
- Per cell group: `model`, `rate`, `seeds`, `limit`, `block_size`, `sampling` (`alg`, `temperature`,
  `top_p`), `tag`, `pairs_with` (AR only), `derive_from` (AR with `hf-generate` only, `tag` required),
  `eos_suppress` (`false` adds the `noeos` tag marker), `grouping` (`topk` on Fast-dLLM v2 only; the
  E3b arms `one-per-word`, `no-adjacent-pair`, `shifted-boundary`, `random-paced`), and `conf_scale`
  (ft-es: Nemotron diffusion and its adapter keys, `engine: batched` only).
- Rate keys: `engine` (`loop`, `batched`, or `hf-generate` on AR), `batch` (batch sizes, for
  `batched` and `hf-generate`), `batching` (`padded` or `length-bucketed`, `batched` only).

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
hours out of the total. `configs/experiments/h001-smoke.yaml` has no AR cell. AR cells are in
`cp3-ar-*.yaml`, `ar-gate-*.yaml`, and the AR key of `nemo-a-*.yaml`. The spec `h001-ar-smoke`, which
the AR runbook names, was never written (see `vault/55-runbooks/runbook-ar-baselines.md`).

## Spec name prefixes

| Prefix | Experiment or purpose |
|---|---|
| `cp0-` to `cp4-` | Comparison experiment (Experiment 1), checkpoints 0 to 4. `cp0-pilot-*` are the checkpoint 0 pilots. |
| `nemo-a-`, `nemo-b-` | Nemotron experiment (Experiment 2). A is checkpoint 1, B is checkpoint 2. |
| `ft-es-` | Spanish fine-tune (Experiment 3). `ft-es-c<N>-*` is checkpoint N. `ft-es-gen*` is the data decode. |
| `gap-` | Paper-gap runs H2 to H4 (`specs/paper_gaps/`). |
| `h001-` | H-001 smoke and pilot specs. |
| `ar-gate-` | AR gate runs. The gate decision is made by `scripts/ar_gate.py`; these specs have no folder in `results/`. |
