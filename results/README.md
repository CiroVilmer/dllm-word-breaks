# results/

The committed results of the project: aggregates (CSV and JSON), the records of each run (logs,
commands, environment, agent transcripts), and the scripts that built the tables and plots. About
1,900 files, 59 MB on disk. The paper is in `paper-acl/`; the Spanish reports are in `reports/`.

## What is not here

- The flat per-cell `items.csv` and `metrics/` files, and the raw `runs/` directory, are gitignored
  (`.gitignore`: `results/*/metrics/`, `results/*/items.csv`, `/runs/`). Some `items.csv` files in
  nested folders are committed, for example `comparison-final/checkpoint-4/analysis/mechanism/`
  and `ft-es/speed/`.
- The generations, per-step traces and per-item files of Experiment 1 are in the Hugging Face
  dataset linked from the root `README.md`. The files there need an access request.

## Folder map

| Folder (pattern) | Experiment | Checkpoint | Spec in `configs/experiments/` |
|---|---|---|---|
| `comparison-final/checkpoint-0` to `checkpoint-4` | 1, comparison | 0 to 4 | the spec is `specs/comparison_experiment/spec-final/`; checkpoint 4 has its own preregistration |
| `cp0-pilot-{mgsm,ifeval,flores}`, `cp0-batch1-mgsm` | 1 | 0 | `cp0-*.yaml` |
| `cp1-main-*`, `cp1-llada-*` | 1 | 1 | `cp1-*.yaml` |
| `cp2-arms-{mgsm,ifeval}` | 1 | 2 | `cp2-arms-*.yaml` |
| `cp3-ar-*`, `cp3-dllm-*` | 1 | 3 | `cp3-*.yaml` |
| `cp4-dllm-*` | 1 | 4 | `cp4-dllm-*.yaml` |
| `planner-vs-model/` | 1, issue 27 | 4 | none; the exploratory analysis of stored per-item rows that `specs/comparison_experiment/checkpoint-4/preregistration.md` cites (`existing_data.py`, `existing_data.txt`), with `audit_recompute.py` |
| `nemotron/checkpoint-1`, `checkpoint-2`, `smoke`, `smoke-lead-checks`, `token_cost` | 2, Nemotron | 1, 2 (smoke: before 1) | `specs/nemotron_experiment/preregistration.md` |
| `nemo-a-mgsm`, `nemo-a-flores` | 2 | 1 | `nemo-a-*.yaml` |
| `nemo-b-mgsm11` | 2 | 2 | `nemo-b-mgsm11.yaml` |
| `ft-es/checkpoint-1`, `checkpoint-2`, `checkpoint-3`, plus `data`, `launch`, `smoke`, `speed`, `training` | 3, ft-es | 1 to 3 | `specs/ft_es_experiment/preregistration.md` |
| `ft-es-c1-mgsm-en`, `ft-es-c1-mgsm-es` | 3 | 1 | `ft-es-c1-*.yaml` |
| `ft-es-c2-flores` | 3 | 2 | `ft-es-c2-flores.yaml` |
| `ft-es-c3-tau` | 3 | 3 | `ft-es-c3-tau.yaml` |
| `paper-gaps/` (`h2`, `h3`, `h4`, `RESULT.md`, `RUNLOG.md`, `GPU_DONE`) | paper gaps H2 to H4 | none | `specs/paper_gaps/preregistration.md` |
| `gap-h2-mgsm`, `gap-h3-ftes-rep`, `gap-h4-nemo-mgsm5`, `gap-h4-v2-mgsm5` | paper gaps | none | `gap-*.yaml` |
| `h001-smoke/` | H-001 smoke test | none | `h001-smoke.yaml` |

The mapping of Experiments 2 and 3 to checkpoints follows `reports/experiment_2_nemotron/README.md`
and `reports/experiment_3_ft_es/README.md`. The Experiment 1 report in `reports/experiment_1/`
covers checkpoints 0 to 3; checkpoint 4 is in `reports/checkpoint_4/`.

Some specs have no folder here: `ar-gate-*` (read by `scripts/ar_gate.py`), `h001-pilot`,
`nemo-b-mgsm11-l2r`, and `ft-es-gen` and `ft-es-gen-pilot`.

## Marker and record files

Checkpoint folders (`comparison-final/`, `nemotron/`, `ft-es/`) and the paper-gap folder use these
files. The worker scripts are in `specs/comparison_experiment/worker/`.

| File | Meaning |
|---|---|
| `DONE` | The checkpoint finished. The launcher (`run.sh`) starts the first checkpoint that has no `DONE`. |
| `HUMAN_APPROVED` | A person signed off the checkpoint. Created by hand, not by the worker. `run.sh` refuses the next checkpoint without it, and requires the file to be newer than the end of the previous checkpoint's last job. `smoke/HUMAN_APPROVED` in `nemotron/` and `ft-es/` gates the worker launch of that experiment in the same way (`AGENTS.md`). |
| `RESULT.md` | The checkpoint's results, with what each number is measured from. Some `RESULT.md` files still say that no human has reviewed them, even where `HUMAN_APPROVED` exists (for example `comparison-final/checkpoint-1`). The gate file records the decision to continue, not a review of the text. |
| `COST.md` | VM wall clock and GPU hours, from the start and end times of each job. |
| `note` | One line with the status at the end of the checkpoint. |
| `launch-env.txt` | The environment at launch: date, commit, dirty flag, Claude Code version, model and effort, GPU. |
| `RUNLOG.md` | The log of each launch and each GPU job. |
| `PROGRESS.md` | A line every 15 minutes while jobs run (`worker/ticker.sh`). |
| `worker-session/session.jsonl` | The transcript of the worker's session. |
| `jobs/<name>/` | One folder per GPU job: `cmd`, `start`, `start_epoch`, `pid`, `end`, `end_epoch`, `exit`, `log`. The `log` files are gitignored. |
| `GPU_DONE` (`paper-gaps/`) | A timestamp: the end of the paper-gap GPU runs. |

The checkpoint 3 result of Experiment 3 (`ft-es/checkpoint-3/RESULT.md`) was written by Claude Code,
not by the worker, as its own header says. It has no `DONE` or `HUMAN_APPROVED`.

## Scripts

Scripts that built the tables and plots sit next to their outputs: `comparison-final/checkpoint-*/plots/`,
`comparison-final/checkpoint-4/analysis/`, and the launch and data scripts under `ft-es/data/`
and `ft-es/launch/`.
