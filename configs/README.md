# configs/

Plain YAML experiment configs (loaded into dataclasses; no Hydra). One file per experiment
setup: model, planner (count rule x grouping rule), block size, cache mode, dataset, seed.
A run copies its resolved config to `runs/<run_id>/config.yaml`.
