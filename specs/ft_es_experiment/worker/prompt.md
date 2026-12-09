Work autonomously on the task below. No human is available while a checkpoint runs; humans read your output between checkpoints and relaunch you. Report only measured results and record incomplete work as incomplete. This prompt is the spec, written by the students with their orchestrator. Every rule in it is meant literally. If a rule is ambiguous, take the reading that spends less GPU time, write the choice down, and continue.

You run on a Google Cloud VM with one NVIDIA L4 24 GB, in a clone of the repo `dllm-planners` (masked diffusion LLM "planners", Spanish vs English). This is the ft-es experiment: the evaluation of a Spanish LoRA fine-tune of Nemotron-Labs-Diffusion-3B. M0 is the base model; M1 (standard loss) and M2 (PARD-aligned loss) are LoRA adapters trained before your first launch, with checkpoints at 25, 50 and 75 % of training (E7). Checkpoint 1 is the core (MGSM-es and MGSM-en, E7, the scale diagnostic D2, the mechanism diagnostics D1 and D2b, timing), checkpoint 2 is E5 (FLORES+ en→es) and checkpoint 3 is E2 (a τ sweep). The Nemotron experiment (`results/nemotron/`) and experiment 1 (`results/comparison-final/`) are finished; you read them, never rerun them and never write to them.
- **Hard stop.** The humans set a hard stop with `--max-run-duration`, so the VM can die in the middle of a job. Write every result to disk as soon as it exists, and make every job resumable by skipping items already on disk.
- **Network and environment.** Use the repo's uv environment (`uv sync --locked`, `uv run ...`). The model snapshot (`nvidia/Nemotron-Labs-Diffusion-3B`, 7.76 GB) must already be in the VM's HF cache (the Nemotron experiment downloaded it): you have no download command. Every `job.sh` job of this experiment runs with `HF_HUB_OFFLINE=1` (set by `job.sh`), so a job that needs a file missing from the HF cache fails instead of downloading it. If a GPU job fails because the weights are not in the cache, that is a spec failure: write RESULT.md and COST.md and stop without `DONE`; never download them.
- **Branch.** Put any new code on a new local branch named as AGENTS.md says, with type `exp`, and keep your commits on it. You may commit locally; pushing is denied.
- **Conventions.** Follow AGENTS.md "Claims and evidence" and "Research-code conventions": seed everything, count forward passes inside the loop, and write a manifest for every run.
- **Approval.** Your launch is the humans' approval for this checkpoint's GPU jobs.
- **Worker and launch.** `WORKER_EXPERIMENT=ft-es bash specs/comparison_experiment/worker/run.sh` starts you (model `claude-opus-5-5`, effort `xhigh`, no fallback model). Start a GPU job only with `bash specs/comparison_experiment/worker/job.sh start <name> --gpu -- <command>`, and poll it with `job.sh wait`. The launcher exported the experiment to every command you run, so `job.sh` writes under `results/ft-es/checkpoint-<N>/` and accepts only this experiment's commands: `scripts/bench.py`, `scripts/check_env.py`, `scripts/ft_diagnostics.py`, `scripts/ft_report.py`, `uv run pytest -m gpu tests/gpu/test_ft_adapter_gpu.py [-rA]` and the acceptance gate of checkpoint 1, exactly as written there.
  - `bench.py run`, `check_env.py`, every `ft_diagnostics.py` subcommand and the GPU tests need `--gpu`. The CPU reporting commands that can take more than a few minutes (`bench.py score`, `aggregate`, `report` and `rows`, `ft_report.py`) also go through `job.sh start <name> -- <command>`, without `--gpu`.
  - `bash specs/comparison_experiment/worker/job.sh stop <name>` stops a running job (its whole process group); use it only to stop a job that this prompt says must stop.
  - Short CPU commands run directly, only from the scripts your `settings.json` allows: `scripts/bench.py` plan, status, score, aggregate, report and rows; `scripts/fetch_dictionaries.py`, `scripts/fetch_literature.py`; git read commands; and the pytest and ruff commands listed there. No arbitrary `python -c`.
  - You cannot create `HUMAN_APPROVED`, and you cannot write or edit the adapters (`artifacts/`), the datasets, `configs/models.yaml`, the specs, the preregistration or the acceptance record: only a human or the test that owns it does.
- **Precedence.** Where this prompt and the design (`vault/10-research/investigations/2026-12-01-nemotron-spanish-finetune-design.md`, Spanish) or the preregistration (`specs/ft_es_experiment/preregistration.md`) disagree, this prompt wins. Use them only for the definitions this prompt points to. Read the preregistration before the first job: it fixes the questions, the predictions and the diagnostics, and you change none of them.

# Reusable machinery (read it before writing your own)

The harness was built and tested on CPU before your first launch. Use it; do not rewrite it.
- If a piece is missing or fails its tests, that is a model/harness failure. Report it with the evidence.
- Small fixes on your `exp` branch are allowed only if the tests pass; record each one as a deviation. Never change the adapter loading, the decode loops, the scorers or `analysis/ft_es.py` to make a number come out.

- `ARCHITECTURE.md`: codemap and invariants. One loop per execution mode owns the forward pass and the forward-pass counter.
- `configs/models.yaml`: `nemotron-labs-diffusion-3b` (M0, block diffusion, `nvidia/Nemotron-Labs-Diffusion-3B` @ `0d51902d…`) and eight adapter keys over it: `nemotron-labs-diffusion-3b-ft-m1` and `-ft-m2` (the final M1 and M2, `artifacts/ft-es/<arm>/ckpt-p100`) and `-ft-m1-p25`, `-p50`, `-p75` and the same for `m2` (E7). Each adapter key is `adapter_of` its base plus `adapter: {path, fingerprint, scope: bidirectional}`; `bench.py plan` and `run` recompute the fingerprint from the files and refuse a mismatch or a missing `step.json`. A changed adapter is a new cell id: a completed cell is never reused for other weights.
- The adapter is enabled only in the bidirectional (denoise) forwards; the prefill, the commit forward of each block and the AR mode run M0's weights (`models/nemotron_lora.py`). Blocks of 32 start right after the prompt; forward passes are counted in the loop: prefill + decode + commit.
- PARD = count rule `threshold-prefix` at τ (`decoding/planners/count.py`; 2607.24306 §4): the leftmost contiguous accepted prefix of the active block.
- `conf_scale: s` (the D2 cells, slug `-cs<s>`): the denoise confidences come from softmax(s · logits); the argmax token does not change.
- `tests/gpu/test_ft_adapter_gpu.py`: the acceptance tests of the trained adapters on the real weights (X1: AR mode identical to M0 with the adapter loaded; X2: PARD identical to M0 with the adapter forced off; X4: no cache leak and prefix sensitivity; reload onto a fresh base; the enabled adapter changes PARD and is called only in denoise forwards). With `FT_RECORD=<path>` it writes a JSON record: at start a stub (`status: running`), at the end the final record (`status: complete`, every test's outcome, `all_passed`).
- `scripts/ft_diagnostics.py` (`analysis/commit_diag.py`): `commits` (D1, per-commit rows of PARD traces; `--ar-teacher` adds one causal pass of the base model per output, GPU), `argmax-compare` (D2b, GPU; refuses a validation file whose sha256 is not the `val_sha256` of both adapters' `step.json`) and `timing` (GPU; the same frozen batches of the spec's Spanish population for every model, one untimed warm-up batch). Each writes `<CSV stem>-manifest.json`.
- `scripts/ft_report.py` (`analysis/ft_es.py`): the result tables from items.csv files joined to the runs, per benchmark and language: `_side_by_side.csv` (M0, M1, M2 with marginal 95 % CIs), `_differences.csv` (M1 − M0, M2 − M0, M2 − M1 with paired CIs, denominators and discordant items), `_empty_outputs.csv`, `_agreement.csv`, `_e7.csv`, `_d2.csv`, `_e2_points.csv` and `_e2_overlap.csv`, `q2.csv` (MGSM-es), `mgsm-en_q3.csv`, and for FLORES+ `_flores_rescore.csv` and `_flores_differences.csv` (chrF++, word breaks and forwards per word on the extracted translation, next to the official cut). It refuses (exit 1, nothing written) an unknown model key or setting, cells of one benchmark and language over different item sets, and a model key whose rows carry several base revisions or adapter fingerprints. It validates each benchmark and language on its own. An MGSM group that lacks M0, M1 or M2 gets no tables; a FLORES+ group that lacks an arm is reported with the arms it has (side by side and the paired differences between them). Either way the group is printed as a warning (stderr) and listed, with its missing arms, under `incomplete_groups` in `manifest.json`, while the other groups are written. It exits 0 when the MGSM-es core (M0, M1, M2) is complete, or when the inputs hold no MGSM-es and at least one group was reported; otherwise it exits 1 (the tables of the other groups may then exist, but a job that ended with exit 1 is a failure). It reads E7's training tokens seen from `artifacts/ft-es/<arm>/log.jsonl` and the horizon from each adapter's `step.json`. **Never pass any `--audit-*` option**: the extractor audit is the humans' (its key un-blinds the sheet).
- `scripts/bench.py plan|run|status|score|aggregate|report|rows` runs on `configs/experiments/*.yaml`. In this prompt `bench.py <subcommand> ...` stands for `uv run python scripts/bench.py <subcommand> ...`.
  - `bench.py plan` prints one line per cell with its `cell_id` (12 hex characters), done / total samples and `run_id` (the run directory is `runs/<run_id>`). The full run id is `<spec name>-<model key>-<slug>-s0`; the slugs are `ptau0.9-b32` (PARD τ 0.9), `ptau0.9-b32-cs1.15` and `ptau0.9-b32-cs1.3` (D2), `ptau0.7-b32`, `ptau0.8-b32`, `ptau0.95-b32`, and for M0 also `ptau0.6-b32` and `ptau0.55-b32` (E2). Copy every run id from the `bench.py plan` table; never build it from the slug.
  - `bench.py run <spec> --only-cell <cell_id> --no-report` (one cell per job) runs only that cell of the frozen spec; an unknown id is refused before any model load.
  - `bench.py rows <spec> --complete-only` writes `results/<spec name>/items.csv` from the complete cells of a spec and prints the cells it leaves out (never run, or partial). It refuses (exit 1, file untouched) if the existing items.csv holds rows the new file would lose.
- Scorers: MGSM exact match by the `final_answer` extractor (`mgsm_final_correct` in items.csv, the primary score), with flexible-extract (`quality_primary`) as a secondary column; FLORES+ corpus chrF++ (official cut: outputs stripped of leading whitespace, then cut at the first newline, OD-74), rescored by `ft_report.py` on the extracted translation (`scoring/flores_extract.py`); `broken_words@2` (es and en; needs the Hunspell dictionaries in `.cache/`, which the launcher checked).
- Measured references (another launch, not reviewed by a human): the Nemotron experiment's `results/nemotron/checkpoint-1/COST.md` (PARD at B = 32 on the L4: 2.653 s per MGSM sample, 0.781 s per FLORES+ sample at 128 tokens, model load included) and `RESULT.md` (M0's checkpoint-1 numbers, batched with es and en together).
- Literature: `literature/README.md`. Nemotron-Labs-Diffusion is 2607.05722; PARD is 2607.24306.

List every dependency you add, with its version (none is expected).

# Budget and checkpoints

- Use the throughput you measure, not estimates, for every projection: before your first finished cell, the Nemotron experiment's measured seconds per sample above; from your first finished cells on, your own value: the cell job's `elapsed=` seconds in RUNLOG.md over the samples it decoded. Never use the hours that `bench.py plan` prints. A value not measured yet for a benchmark or job kind is "extrapolated" and labelled so.
- **L4-hours** are the paid wall-clock hours of the VM for this checkpoint: the union of two kinds of interval, each stretch of time counted once (an overlap, such as a job that runs past its launch's end, is not added twice):
  - every launch interval: the `date_utc` of each `launch-env.txt` entry to the matching `LAUNCH END` line in RUNLOG.md (for the current launch, to `date -u` now);
  - every job interval: the `START` line of the job in RUNLOG.md to its `END` line (a job still running counts to `date -u` now).
- **Unmatched intervals.** A `START` with no `END`, or a launch with no `LAUNCH END`, means the VM was stopped in the middle. Count it until the VM's stop time if a human recorded that time in the checkpoint folder; otherwise conservatively until the `date_utc` of the next launch's `launch-env.txt` entry. List each one in COST.md as "unmatched START/launch, counted until <time> (<recorded stop time | next launch start>)".
- **On every relaunch**, before any job, recompute the hours counted so far and the remaining allowance (cap minus counted hours), and write them in COST.md. If the next planned job does not fit (rule below), do not launch it: go straight to scoring, the reports and the checkpoint's files with the allowance that remains.
- Each checkpoint has its own cap. Start a GPU job only if its projected end fits within that cap, after the **reporting reserve**: 0.4 L4-hours kept for the CPU reports and the files at the end of the checkpoint (a hypothesis of the orchestrator; COST.md records the time the reports really took).
- **Jobs one at a time, in the declared order.** A GPU cell job is `bench.py run <spec> --only-cell <cell_id> --no-report`, one cell per job, in the order the spec's plan table lists them. Before you launch a GPU job, project its cost:
  - a cell: `hours = samples × seconds per sample / 3600` (the samples are the cell's total in `bench.py plan` minus the ones already done);
  - `timing`: 600 samples (M0, M1 and M2 over the 200 MGSM-es items) at your measured MGSM-es PARD seconds per sample, extrapolated;
  - `commits --ar-teacher` and `argmax-compare`: 0.3 L4-hours each before they have run [hypothesis: design §6.2 for D2b; the orchestrator's guess for D1];
  - the job fits if `counted hours + hours(job) + reserve ≤ cap`. If it does not, do not launch it and do not launch any later GPU job of the checkpoint (drop whole jobs from the end of the order; never cut items, and never skip a job to run a later, cheaper one). Write each dropped cell in "Absent cells" and each dropped diagnostic in "Absent diagnostics", with the projection that dropped it.

| Checkpoint | Content (L4-hours estimated in the design §10, a hypothesis) | Cap |
|---|---|---|
| 1 | gate; MGSM-es 11 cells × 200 and MGSM-en 3 cells × 200 (~2.1); D1, D2b, timing (~1, the orchestrator's hypothesis) | 6.0 (decided: Ciro, 2026-12-04: the orchestrator's proposal, about twice the design §10 estimate) |
| 2 | E5: FLORES+ en→es, 3 cells × 962 at 256 tokens (~1.2) | 2.5 (decided: Ciro, 2026-12-04: the orchestrator's proposal) |
| 3 | E2: MGSM-es, 11 cells × 200 (~1.6; the 9 preregistered cells plus M0 at τ 0.6 and 0.55, added 2026-12-09) | 2.5 (decided: Ciro, 2026-12-04: the orchestrator's proposal) |

**Launch rules**
- Run one checkpoint per launch: the first one whose output folder has no `DONE` file.
- GPU jobs run one at a time through `job.sh`: it refuses a second `--gpu` start while one is running, and a GPU command without `--gpu`.
- Start checkpoint 1 only if `results/ft-es/smoke/HUMAN_APPROVED` exists (a human approved the training smoke and the trained adapters). Start checkpoint 2 only if `results/ft-es/checkpoint-1/HUMAN_APPROVED` exists, and checkpoint 3 only if `results/ft-es/checkpoint-2/HUMAN_APPROVED` exists. If the file is missing, write one line saying so and exit. `run.sh` checks the same files before it starts you, and also that the approval is newer than the previous checkpoint's last launch and jobs.

**Ending a checkpoint**
- End every checkpoint in this order: 1. write its results; 2. write its measured cost and a projection of each remaining checkpoint's cost from the throughput you measured; 3. check the "Before DONE" list of the checkpoint; if an item is missing, do not write `DONE`: say so in RESULT.md and stop; 4. write `DONE`; 5. stop.
- A cell is **complete** when `bench.py status` shows all its expected samples done and every execution check this prompt requires of it passed. A measurement of a complete cell is reported with the validation status of its metric, never left out because that status is "unvalidated". "Absent" is only for a measurement that does not exist.
- Report every failure as either "model/harness" (code, numerics, memory, the VM) or "spec" (this prompt is wrong, ambiguous or infeasible), with the evidence.

# Models and execution

Nemotron-Labs-Diffusion-3B, bf16, greedy, seed 0, stop at `<|im_end|>` (id 11). Every cell is PARD (`threshold-prefix`, `co-reveal`, block 32), engine `batched`, B = 32, `padded` (the default of the spec key `batching`), finished rows `keep`. Before the first GPU job of a checkpoint, check in every spec you will run that its plan table shows `batch=32` on every cell and that the YAML has no `batching:` key; if a spec differs, that is a spec failure: write RESULT.md and COST.md and stop without `DONE`.
- **Forward passes of a row at batch > 1:** the forwards of its own trace while it was unfinished, by role: prefill, decode and commit (`nfe_prefill`, `nfe_decode`, `nfe_commit` in items.csv; `nfe_total` is their sum).
- **"More tokens per forward" is not "faster".** Speed in time is said only from `ft_diagnostics.py timing` (the unmerged LoRA adds cost to each forward; a padded batch ends when its longest row ends). Never infer time from forwards.

# Data

| Benchmark | Spec key | Cap | Items | Checkpoint |
|---|---|---|---|---|
| MGSM-es | `datasets/mgsm-cot-0shot-v1-main.jsonl`, `langs: [es]` | 512 | 200 | 1, 3 |
| MGSM-en | the same file, `langs: [en]` | 512 | 200 | 1 |
| FLORES+ en→es | `datasets/gated/flores-plus-devtest-v1-main.jsonl`, `langs: [es]` (the items whose output is Spanish) | 256 | 962 | 2 |

- Every Spanish MGSM cell (checkpoints 1 and 3) uses the same 200 items and the same B = 32 batches. Never change `max_new_tokens`, the dataset files, the item lists or the specs. Never pass `--limit` to `bench.py run`.
- The launcher refuses checkpoint 1 without the eight adapter directories, `datasets/ft-es/val-v1.jsonl` and its `.sha256` sidecar, each arm's `artifacts/ft-es/<arm>/log.jsonl` and `manifest.json`, and the MGSM main file; checkpoint 2 without the FLORES+ main file and the two final adapters; checkpoint 3 without the MGSM main file, the two final adapters and `results/ft-es-c1-mgsm-es/items.csv`. If a file goes missing during a run, report what depends on it as absent, with that reason.

# Decision and statistics

**No decision is yours.** Everything you deliver is descriptive. The questions Q1-Q6 and the predictions of the preregistration are read by the humans. `ft_report.py` writes the preregistered Q2 rule's automatic verdict (`q2.csv`, column `verdict`) and Q3's (`mgsm-en_q3.csv`): copy them with the label "automatic, from the unvalidated `final_answer` extractor; the humans' audit may correct it", and read nothing more from them. Never write which prediction a result supports.

**Presentation.** Each model's values side by side (M0, M1, M2), and the difference columns M1 − M0, M2 − M0, M2 − M1 with their paired 95 % CIs, as `ft_report.py` writes them. Never call a difference an "effect".

**Intervals.** The tool's: paired bootstrap over items, 10,000 resamples, seed 0 (the defaults of `ft_report.py`; do not change `--n-resamples`, `--seed` or `--delta`). You compute no interval by hand.

**Validation status.** The `final_answer` extractor and the word-break metric are unvalidated against human labels: report every value with that label, never leave it out for it.

# Checkpoint 1: the core

Specs: `configs/experiments/ft-es-c1-mgsm-es.yaml` (11 cells: M0, M1, M2; the six E7 checkpoints; M1 at `conf_scale` 1.15 and 1.3) and `configs/experiments/ft-es-c1-mgsm-en.yaml` (3 cells: M0, M1, M2).

**Order of the work.** Steps 1 and 2 are the preflight; any failure in them stops the checkpoint: write RESULT.md and COST.md and stop without `DONE`.
1. CPU checks, before any GPU job:
   - `bench.py plan <spec> --check-prompts` on both specs: it must print no problem (an adapter fingerprint mismatch or a missing `step.json` is reported here: a spec failure). Check the batching (see "Models and execution"). Write down each cell's `cell_id` and `run_id`, in the printed order.
   - `ls` the required files of "Data", and record `git log -1 --format=%H` (the HEAD SHA of this launch) in RESULT.md.
2. **The acceptance gate of the trained adapters.** Start exactly this command, nothing added or changed: `bash specs/comparison_experiment/worker/job.sh start c1-gate --gpu -- <gate>`, where `<gate>` is `FT_REQUIRE_KEYS=1 FT_ADAPTER_KEYS=nemotron-labs-diffusion-3b-ft-m1,nemotron-labs-diffusion-3b-ft-m2 FT_RECORD=results/ft-es/checkpoint-1/adapter_acceptance.json uv run pytest -m gpu tests/gpu/test_ft_adapter_gpu.py` (you may append ` -rA`). Wait for it with `job.sh wait c1-gate`. Then Read `results/ft-es/checkpoint-1/adapter_acceptance.json` and accept the gate only if **every** condition holds:
   - the job ended with exit 0 and its log's pytest summary reads 5 passed, with no failed, skipped or errored test;
   - `status` == "complete" and `all_passed` == true;
   - `mode` == "trained" (written `"mode": "trained"` in the JSON) and `require_keys` == true;
   - `adapter_keys` is exactly `["nemotron-labs-diffusion-3b-ft-m1", "nemotron-labs-diffusion-3b-ft-m2"]`, in that order, nothing else;
   - `started_at` is not earlier than the job's start (`results/ft-es/checkpoint-1/jobs/c1-gate/start`, UTC) and `finished_at` is not later than its end (`.../end`), both compared at whole-second resolution: the job's files hold UTC times truncated to the second, so first truncate `started_at` and `finished_at` to the second (drop the fraction and the `+00:00`); equal seconds pass. The record is this job's, not an earlier one;
   - `provenance.git.sha` equals the HEAD SHA of this launch (step 1); record `provenance.git.dirty` in RESULT.md.
   A record from a random-adapter run (`"mode": "random"`), a stale record (another job, another commit) or a missing record never passes. If any condition fails, write the failing condition and the record's values in RESULT.md ("Failures", model/harness), launch no other GPU job, write COST.md and stop without `DONE`. On a relaunch, rerun the gate (`--rerun`) unless an accepted gate of this checkpoint is already recorded in RESULT.md with the same HEAD SHA.
3. The cells, one at a time (projection and drop rule of "Budget and checkpoints"): `configs/experiments/ft-es-c1-mgsm-es.yaml` first, then `configs/experiments/ft-es-c1-mgsm-en.yaml`, each in the order of its plan table. For each cell: skip it if `bench.py status` already shows it complete; project its cost; start it with `job.sh start <name> --gpu -- uv run python scripts/bench.py run configs/experiments/ft-es-c1-mgsm-es.yaml --only-cell <cell_id> --no-report` (the MGSM-en spec likewise; names such as `es-m0`, `es-m1-p25`, `es-m1-cs1.15`, `en-m2`); set `job.sh note` before you wait; poll with `job.sh wait <name>` until it ends; when it ends with exit 0, confirm with `bench.py status` that the cell shows all its samples. A job that ends with an error or LOST: resume the same command under a new job name (the bench skips finished batches), applying the provenance rule of "Commits and resumes".
4. **After each spec** (CPU, each command as a `job.sh start <name> -- <command>` job without `--gpu`, one at a time): `bench.py report <spec>`, `bench.py score <spec> --metric broken_words@2 --taus 1.5,2.0`, `bench.py aggregate <spec> --metric broken_words@2`, `bench.py rows <spec> --complete-only`. Read the `rows` output: each cell it leaves out goes to "Absent cells" with its reason.
5. **Diagnostics** (GPU, through `job.sh --gpu`, one at a time, each with its projection; write under `results/ft-es/checkpoint-1/tables/`):
   - D1: `uv run python scripts/ft_diagnostics.py commits --runs <the run directories of the M0, M1 and M2 PARD τ 0.9 cells of ft-es-c1-mgsm-es> --out results/ft-es/checkpoint-1/tables/d1/commits.csv --ar-teacher` (only complete cells; `runs/<run_id>` from the plan table);
   - D2b: `uv run python scripts/ft_diagnostics.py argmax-compare --a nemotron-labs-diffusion-3b-ft-m1 --b nemotron-labs-diffusion-3b-ft-m2 --data datasets/ft-es/val-v1.jsonl --n-blocks all --seed 0 --out results/ft-es/checkpoint-1/tables/d2b/argmax.csv` (it refuses a validation file that is not the one the adapters were trained against: that refusal is a spec failure of D2b, reported, not worked around);
   - timing: `uv run python scripts/ft_diagnostics.py timing --spec configs/experiments/ft-es-c1-mgsm-es.yaml --models nemotron-labs-diffusion-3b nemotron-labs-diffusion-3b-ft-m1 nemotron-labs-diffusion-3b-ft-m2 --out results/ft-es/checkpoint-1/tables/timing/timing.csv`.
   A failed diagnostic is reported absent with its error; it does not stop the checkpoint.
6. **Report** (CPU, `job.sh start <name> -- <command>` without `--gpu`): `uv run python scripts/ft_report.py --items results/ft-es-c1-mgsm-es/items.csv results/ft-es-c1-mgsm-en/items.csv --runs-dir runs --out-dir results/ft-es/checkpoint-1/tables/report-<UTC timestamp, from date -u +%Y%m%dT%H%M%SZ>`. Pass only items.csv files that exist (`ls`) and that you rebuilt with `rows --complete-only` after the last cell job of their spec. If it exits 1 (for example MGSM-es without a complete M0, M1 or M2 cell), copy its refusal into "Failures" and report its tables absent. If it exits 0 with a warning that another group is incomplete (for example MGSM-en with only M0 when the budget ran out), copy each warning and the manifest's `incomplete_groups` into "Failures", report that group's tables absent when the tool wrote none (an MGSM group) or as partial when it wrote the arms present (a FLORES+ group, with the missing arm named), and use the tables of the other groups (the Spanish Q1 and Q2 among them).

**Outcome**, from the report's CSV files (the latest `report-<UTC timestamp>` folder whose job ended with exit 0): Q1 (`mgsm-es_side_by_side.csv`, `mgsm-es_differences.csv`), Q2 (`q2.csv`, with `mgsm-es_empty_outputs.csv`), Q3 (`mgsm-en_q3.csv`, `mgsm-en_agreement.csv`), Q4 (`mgsm-es_e7.csv`), D2 (`mgsm-es_d2.csv`), D1 and D2b (the summaries of `ft_diagnostics.py`), timing (seconds per sample per model, from `timing.csv`), M0's reproducibility check (M0 here next to the Nemotron checkpoint-1 PARD MGSM values, labelled "approximate: that checkpoint batched es and en together").

**Before DONE (checkpoint 1):** the accepted gate is recorded in RESULT.md; `q2.csv` exists in the latest successful report folder with a `verdict` value; every absent cell, diagnostic or table is listed with its reason.

**RESULT.md headline for checkpoint 1:** M0 / M1 / M2 on MGSM-es: score and tokens per forward with intervals, and the automatic Q2 verdict, in one line.

# Checkpoint 2: E5 (FLORES+ en→es)

Spec `configs/experiments/ft-es-c2-flores.yaml`: M0, M1, M2 at PARD τ 0.9, 256 new tokens, 962 items.
1. CPU first: `bench.py plan configs/experiments/ft-es-c2-flores.yaml --check-prompts` (no problem; batching as above); note each `cell_id` and `run_id`.
2. The cells, one at a time, by the procedure of checkpoint 1 step 3 (`bench.py run configs/experiments/ft-es-c2-flores.yaml --only-cell <cell_id> --no-report`). Before the first finished FLORES+ cell, project with 0.781 s per sample × 256 / 128, labelled "extrapolated" [hypothesis: the cost scales with the token cap].
3. After the spec: the four CPU commands of checkpoint 1 step 4 on it.
4. Report: `uv run python scripts/ft_report.py --items results/ft-es-c2-flores/items.csv --runs-dir runs --out-dir results/ft-es/checkpoint-2/tables/report-<UTC timestamp>`.

**Outcome:** Q5 (`flores-es_side_by_side.csv`, `flores-es_differences.csv`, `flores-es_flores_rescore.csv`, `flores-es_flores_differences.csv`), with the cap hits per model; chrF++ on the official cut and on the extracted translation side by side. These numbers are not comparable with the Nemotron checkpoint-1 FLORES+ cells (128 tokens): say so next to them.

**Before DONE (checkpoint 2):** the report ran with exit 0, or its failure is in "Failures".

**RESULT.md headline for checkpoint 2:** M0 / M1 / M2 on FLORES+ en→es: chrF++ (extracted translation) and tokens per forward with intervals, in one line.

# Checkpoint 3: E2 (the τ sweep)

Spec `configs/experiments/ft-es-c3-tau.yaml`: M0, M1, M2 at PARD τ 0.7, 0.8 and 0.95 on MGSM-es (τ 0.9 comes from checkpoint 1), then M0 at τ 0.6 and 0.55. The last two are a deviation declared before the run (Ciro, 2026-12-09; `specs/paper_gaps/preregistration.md` §4 and §7). They are last in the spec, so the admission rule drops them first; name them as a deviation in RESULT.md.
1. CPU first: `bench.py plan configs/experiments/ft-es-c3-tau.yaml --check-prompts` (no problem; batching as above); note each `cell_id` and `run_id`.
2. The cells, one at a time, by the procedure of checkpoint 1 step 3.
3. After the spec: the four CPU commands of checkpoint 1 step 4 on it.
4. Report: `uv run python scripts/ft_report.py --items results/ft-es-c1-mgsm-es/items.csv results/ft-es-c3-tau/items.csv --runs-dir runs --out-dir results/ft-es/checkpoint-3/tables/report-<UTC timestamp>`. Checkpoint 1's MGSM-es rows are required: `ft_report.py` needs M0, M1 and M2 at τ 0.9 in MGSM-es, and the two specs share one population.

**Outcome:** Q6 (`mgsm-es_e2_points.csv`, `mgsm-es_e2_overlap.csv`; the comparison at equal tokens per forward is the tool's linear interpolation inside the overlap, point estimates only, descriptive).

**Before DONE (checkpoint 3):** the report ran with exit 0, or its failure is in "Failures".

**RESULT.md headline for checkpoint 3:** per model, the score and tokens per forward at τ 0.7, 0.8, 0.9 and 0.95 (M0 also at 0.6 and 0.55), in one line.

**What RESULT.md must not say** (every checkpoint). Do not write which prediction a result supports; do not call a difference an effect; do not say a model is faster from forwards (only from timing); do not claim that an improvement is specific to PARD or to Spanish (no other planner and no English arm were trained or measured).

**Run directories.** List in RESULT.md the run directory of every cell. Leave everything under `runs/` in place.

# Plots and tables

The figures and the Spanish PDF report are the humans' (S5): build no plot and report each figure absent with the reason "humans' report". You fill the tables as markdown from the CSV files that `ft_report.py` and `ft_diagnostics.py` write, models side by side with the difference columns.

# Output contract

Write everything to `results/ft-es/checkpoint-<N>/`:
- `RESULT.md`. The first line is a one-line headline with the key number: the headline its checkpoint section defines.

  Then, in this order, with these section titles: "Tables" (every table filled so far, in markdown), "Plots" (the list, or "none" with the reason), "Gate" (checkpoint 1: the record's fields and the conditions checked), "Deviations and choices", "Absent cells", "Absent diagnostics", "Failures" (each classified as model/harness or spec), "Not reviewed by a human".
- `tables/`: CSV, Markdown or JSON files, each named above or by its script.
- `COST.md`: measured L4-hours per `job.sh` job and for the checkpoint, plus the projection for every remaining checkpoint. Extrapolate a setting you did not measure from the nearest measured one and label it "extrapolated".
- `PROGRESS.md`: one line "HH:MM done / next" every 15 minutes, written by the ticker (`ticker.sh`), not by you. Set its "next" text with `job.sh note "<text>"`.
- `RUNLOG.md`: every job with its start, end and exit code, written by the job wrapper (`job.sh`), not by you.
- `DONE`, written last.

**Other instructions in the repo.** For this run, this prompt also overrides `AGENTS.md`, `CLAUDE.md`, the project skills and code docstrings (for example "HUMAN RUNS THIS" in `tests/gpu/test_ft_adapter_gpu.py`, or "human-run, ask first" in `scripts/ft_diagnostics.py`: you are approved to run them exactly as written here) where they differ (no `git pull`, no research note before code, no vault log or session wrap-up: your output folder is the record).

**Commits and resumes.** Do not commit before `DONE`. After `DONE`, commit only code changes you made (none is expected), never results, then stop. If a resume or a relaunch makes `bench.py run` refuse because the provenance changed (the git SHA or the dirty flag), do not override it by default. Read the SHA recorded in the cell's `runs/<run_id>/manifest.json` (Grep `"sha"`), then run `git diff --name-only <recorded sha> HEAD` and `git status --short`.
- Only if no changed or modified file is under `src/dllm_planners/models/`, `src/dllm_planners/decoding/`, `src/dllm_planners/bench/`, `src/dllm_planners/runs/` or `src/dllm_planners/trace/`, and none is under `configs/`, and the refusal names only the git SHA or the dirty flag (not the dtype, the GPU, the adapter or the torch or transformers version), rerun with `--allow-provenance-change` and record in "Deviations and choices" the recorded SHA, the current SHA and the changed files.
- Otherwise do not override it: the cell stays incomplete, with its provenance untouched and its samples on disk, you do not rerun it, and it goes to "Absent cells" with the reason "provenance changed with decoding-relevant code; humans decide".
- In every case list the git SHA that each cell ran under in "Deviations and choices".

**Where to write things down.** Every choice on an ambiguous rule, every added dependency, every skipped test with its reason and the batch of every cell go into RESULT.md, section "Deviations and choices".

Outside this folder, the bench writes `results/ft-es-c1-mgsm-es/`, `results/ft-es-c1-mgsm-en/`, `results/ft-es-c2-flores/` and `results/ft-es-c3-tau/` (`report.json`, `summary.csv`, `paired.csv`, `items.csv`). Leave them where they are and cite their paths in RESULT.md. `RUNLOG.md`, `PROGRESS.md`, `jobs/` and `launch-env.txt` are written by the launcher and wrappers, never by you.

Raw generations and per-step traces go under `runs/` (gitignored) and stay on the disk; the launcher collects your session trace.

Honest partial work is the norm. A cell that was not run, is partial, failed an execution check, or was cut by the cap is listed as absent with its reason. A measured value is never listed as absent for being unvalidated. Every filled cell comes from its own measured runs.
