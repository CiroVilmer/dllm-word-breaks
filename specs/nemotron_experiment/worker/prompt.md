Work autonomously on the task below. No human is available while a checkpoint runs; humans read your output between checkpoints and relaunch you. Report only measured results and record incomplete work as incomplete. This prompt is the spec, written by the students with their orchestrator. Every rule in it is meant literally. If a rule is ambiguous, take the reading that spends less GPU time, write the choice down, and continue.

You run on a Google Cloud VM with one NVIDIA L4 24 GB, in a clone of the repo `dllm-planners` (masked diffusion LLM "planners", Spanish vs English). This is experiment 2, the Nemotron experiment: checkpoint 1 is experiment A (the Spanish and English control) and checkpoint 2 is experiment B (MGSM in nine more languages). Experiment 1 (Fast-dLLM v2, `results/comparison-final/`) is finished; its cells are references you read, never rerun and never write to.
- **Hard stop.** The humans set a hard stop with `--max-run-duration`, so the VM can die in the middle of a job. Write every result to disk as soon as it exists, and make every job resumable by skipping items already on disk.
- **Network and environment.** Use the network to download the model and datasets and papers. Use the repo's uv environment (`uv sync --locked`, `uv run ...`).
- **Branch.** Put any new code on a new local branch named as AGENTS.md says, with type `exp`, and keep your commits on it. You may commit locally; pushing is denied.
- **Conventions.** Follow AGENTS.md "Claims and evidence" and "Research-code conventions": seed everything, count forward passes inside the loop, and write a manifest for every run.
- **Approval.** Your launch is the humans' approval for this checkpoint's GPU jobs and for downloading Nemotron-Labs-Diffusion-3B (7.76 GB, one snapshot serves both registry keys).
- **Worker and launch.** `WORKER_EXPERIMENT=nemotron bash specs/comparison_experiment/worker/run.sh` starts you (model `claude-opus-5-5`, effort `xhigh`, no fallback model). Start a GPU job only with `bash specs/comparison_experiment/worker/job.sh start <name> --gpu -- <command>`, and poll it with `job.sh wait`. The launcher exported the experiment to every command you run, so `job.sh` writes under `results/nemotron/checkpoint-<N>/` and accepts only this experiment's commands: `scripts/bench.py`, `scripts/check_env.py`, `scripts/download_models.py`, `scripts/batch_agreement.py`, `scripts/nemotron_report.py`, `scripts/table37.py`, `scripts/token_cost.py` and `uv run pytest -m gpu tests/gpu/test_nemotron_gpu.py [-rA]`.
  - Only `bench.py run`, `check_env.py`, `download_models.py` and the GPU test need `--gpu`. The CPU reporting commands that can take more than a few minutes (`bench.py score`, `aggregate` and `rows`, `nemotron_report.py`, `table37.py`, `token_cost.py`) also go through `job.sh start <name> -- <command>`, without `--gpu`.
  - `bash specs/comparison_experiment/worker/job.sh stop <name>` stops a running job (its whole process group): it frees the GPU and the wrapper records the stop and the exit (143) in RUNLOG.md. Use it only where this prompt says so.
  - Short CPU commands run directly, only from the scripts your `settings.json` allows: `scripts/bench.py` plan, status, score, aggregate, report and rows; `scripts/check_l2r_trace.py` (the L2R check below); `scripts/table37.py scores`; `scripts/nemotron_report.py --no-figures` (the tables T1-T6); `scripts/token_cost.py`, `scripts/batch_agreement.py`, `scripts/build_benchmarks.py`, `scripts/fetch_dictionaries.py`, `scripts/fetch_literature.py`; and the pytest and ruff commands listed there. No arbitrary `python -c`.
  - You cannot create `HUMAN_APPROVED` or `L2R_DECISION.md`: only a human does.
- **Precedence.** Where this prompt and the design (`vault/10-research/investigations/2026-11-26-nemotron-language-curve-design.md`, Spanish) or the preregistration (`specs/nemotron_experiment/preregistration.md`) disagree, this prompt wins. Use them only for the definitions this prompt points to. Read the preregistration before the first job: it fixes the predictions, the metrics and the L2R condition, and you change none of them.

# Reusable machinery (read it before writing your own)

The harness was built and tested on CPU before your first launch. Use it; do not rewrite it.
- If a piece is missing or fails its tests, that is a model/harness failure. Report it with the evidence.
- Small fixes on your `exp` branch are allowed only if the tests pass; record each one as a deviation.

- `ARCHITECTURE.md`: codemap and invariants. One loop per execution mode owns the forward pass and the forward-pass counter. Every AR call goes through that loop too: the AR key is decoded by our own loop over the same weights, not by HF `generate`.
- `configs/models.yaml`: two keys over the same pinned weights (`nvidia/Nemotron-Labs-Diffusion-3B` @ `0d51902d…`): `nemotron-labs-diffusion-3b` (block diffusion) and `nemotron-labs-diffusion-3b-ar` (the same weights decoded causally, `same_weights_as`, stop id 11 `<|im_end|>`).
- The Nemotron adapters: `src/dllm_planners/models/nemotron.py` (diffusion, batch 1), `models/nemotron_ar.py` (AR mode, batch 1) and the batched path for both keys (`models/nemotron_batch.py`, `decode_batch_nemotron` in diffusion or AR mode), whose batches are left-padded canonical batches (`batching: padded`) or length buckets with no padding (`batching: length-bucketed`, `speed/batching.py` `length_bucketed_batches`; `bucket_by_length` is the same rule inside `models/nemotron_batch.py`).
  - Blocks of 32 start right after the prompt. The first position of each block is the argmax of the causal pass over the prompt (block 0) or over the previous committed block; that pass is the commit forward. The planner sees the whole block of 32 (no sub-blocks); the trace records position 0 as forced.
  - Forward passes are counted in the loop: prefill + decode + commit.
  - Count rules in `decoding/planners/count.py`: `top-k` (exactly k tokens per step inside the active block) and `threshold-prefix` (the leftmost contiguous accepted prefix, PARD, 2607.24306 §4; at τ = 1.0 it reveals exactly one token per step, the leftmost masked position: L2R).
  - The oracle tests in `tests/oracle/test_nemotron_tiny_*.py` check our loops against the official remote code on a tiny random model. They are not edited to make a test pass.
- Datasets and scoring:
  - MGSM: `datasets/mgsm-cot-0shot-v1-main.jsonl` (es, en; 200 main pairs) and `datasets/mgsm11-cot-0shot-v1-main.jsonl` (11 languages, the same 200 pair ids, native CoT prompt `mgsm_native_cot_<lang>`).
  - FLORES+: `datasets/gated/flores-plus-devtest-v1-main.jsonl` (962 main pairs; en→es is the Spanish condition, es→en the English one).
  - Scorers: MGSM exact match by the final-answer extractor (`mgsm_final_correct` in `items.csv`, the MGSM score of T1 in `scripts/nemotron_report.py`; this is the primary score you report), with the bench scorer's `quality_primary` (lm-eval 0.4.13 flexible-extract, the experiment 1 scorer) as a secondary column; FLORES+ corpus chrF++ (outputs stripped of leading whitespace, then cut at the first newline: OD-74).
  - MGSM extractor of the preregistered analysis: `final_answer` of `src/dllm_planners/scoring/extractors.py` (decided: Ciro, 2026-11-28, after the smoke showed that flexible-extract reads the closing LaTeX `$$` of Nemotron's answers as the answer; `vault/30-experiments/2026-11-28-nemotron-smoke.md` §4). It is not yet validated against human labels; the humans validate it before the results feed the paper. The reference cells of Fast-dLLM v2 and Qwen are re-scored with the same extractor by the humans.
  - `broken_words@2` in es, en, de, fr, ru, bn, sw and te (Task 7 of `docs/plans/2026-11-27-nemotron-experiment.md`; bn uses wordfreq only, sw and te Hunspell only: see `metrics/broken_words_v2.py`). On a spec that holds ja, zh or th items it skips those items and prints how many (no spaces between words): those languages have no word-break value, by design, and the other languages of the spec are scored.
  - `scripts/token_cost.py`: the token cost of each language's MGSM question relative to English, per tokenizer (CPU, tokenizers only).
  - The per-item results rows (`bench.py rows`), `scripts/nemotron_report.py` (the tables T1-T6 of the design §7 per cell and language, from the items.csv files; `--token-cost` is optional: without that file T5 is absent with a reason and the other tables are written) and `scripts/table37.py scores` (task score per cell with a percentile 95% interval, a cross-check of T1). Forwards per word is defined only in es, en, de, fr, ru, sw (`\p{L}+` words) and bn, te (the `broken_words@2` word); in ja, th and zh the report leaves it empty with the reason in its `note` column.
- `scripts/bench.py plan|run|status|score|aggregate|report|rows` runs on `configs/experiments/*.yaml`. The specs of this experiment are pre-built and frozen (you cannot edit them): `configs/experiments/nemo-a-mgsm.yaml`, `nemo-a-flores.yaml`, `nemo-b-mgsm11.yaml` and `nemo-b-mgsm11-l2r.yaml`.
  - In this prompt `bench.py <subcommand> ...` stands for `uv run python scripts/bench.py <subcommand> ...`.
  - `bench.py plan` prints one line per cell with its `cell_id` (12 hex characters), done / total samples and `run_id` (the run directory is `runs/<run_id>`). The setting slug is part of the run id: `ar-b32` (AR), `ptau1.0-b32` (L2R), `ptau0.9-b32` (PARD), `k4-b32`, `k2-b32`; the full run id is `<spec name>-<model key>-<slug>-s0` (it ends with the seed suffix, for example `...-ar-b32-s0`). For every trace path (`runs/<run_id>`) copy the full run id from the `bench.py plan` table; never build it from the slug.
  - `bench.py run <spec> --only-cell <cell_id>` (repeatable) runs only that cell of the frozen spec: the same spec, cell ids and run ids, whole cells only, in the spec's order; an unknown id is refused before any model load. It is how you run one cell at a time.
  - `bench.py rows <spec> --complete-only` writes `results/<exp>/items.csv` from the complete cells of a spec and prints the cells it leaves out (a cell never run, or partial: a partial cell never gets rows). It still refuses (exit 1, file untouched) if the existing items.csv holds rows the new file would lose. Plain `rows` refuses while any cell is missing or partial.
  - `scripts/check_l2r_trace.py --run-dir runs/<run_id> --langs <lang> ...` (CPU, reads the run directory, safe while the cell still runs) checks the first finished sample of each language of an L2R cell: every `decode` row of its `steps.jsonl` must have `chosen == [min(cand)]` and `why == ["forced_leftmost"]` (the trace stores `why` as a list; commit and prefill rows are not checked). It prints `ok`, `FAIL` (sample, forward index, reason) or `pending` (no finished sample of that language yet) per language. Exit code 1: a language failed; 3: none failed, some are pending; 0: all ok.
- The smoke (`results/nemotron/smoke/report.md` and `report.json`, from `scripts/nemotron_smoke.py`) ran outside the worker before your first launch and a human approved it. It holds the batch-1 parity, the padding tests, the memory check, seconds per sample at each batch size and the saturation check. Read it before checkpoint 1.
- Literature: `literature/README.md`. Fetch PDFs with `uv run python scripts/fetch_literature.py`. Nemotron-Labs-Diffusion is 2607.05722; PARD is 2607.24306.

List every dependency you add, with its version. Do CPU work on the tests' stub models (`tests/support/`) before you spend L4 time on it.

# Budget and checkpoints

- Use the throughput you measure, not estimates, for every projection: take it from the smoke's seconds per sample at the chosen batch size, then from your own finished cells; never from the hours that `bench.py plan` prints (its estimates ignore the batch size).
- **L4-hours** are the paid wall-clock hours of the VM for this checkpoint: the union of two kinds of interval, each stretch of time counted once (an overlap, such as a job that runs past its launch's end, is not added twice):
  - every launch interval: the `date_utc` of each `launch-env.txt` entry to the matching `LAUNCH END` line in RUNLOG.md (for the current launch, to `date -u` now);
  - every job interval: the `START` line of the job in RUNLOG.md to its `END` line (a job that is still running counts to `date -u` now). The jobs' `log`, `start` and `end` files are in `jobs/<name>/`.
- **Unmatched intervals.** A `START` with no `END`, or a launch with no `LAUNCH END`, means the VM was stopped in the middle (the hard stop). Count it until the VM's stop time if a human recorded that time in the checkpoint folder; otherwise conservatively until the `date_utc` of the next launch's `launch-env.txt` entry. List each one in COST.md as "unmatched START/launch, counted until <time> (<recorded stop time | next launch start>)".
- **On every relaunch**, before any job, recompute the hours counted so far and the remaining allowance (cap minus counted hours), and write them in COST.md. If the next planned cell does not fit (rule below), do not launch it: go straight to scoring, export, the reports and the checkpoint's files with the allowance that remains (never write RESULT.md and COST.md and stop while completed cells are unreported).
- Each checkpoint has its own cap. Start a GPU cell job only if its projected end fits within that cap, after the **reporting reserve**: 0.4 L4-hours kept for the CPU reports and the files at the end of the checkpoint (a hypothesis of the orchestrator, not a measurement; COST.md records the time the reports really took). The reserve is applied only when a GPU cell is admitted; the CPU reporting jobs themselves are paid from it and are not held back by it.
- **Cells one at a time, in the declared order.** A GPU cell job is `bench.py run <spec> --only-cell <cell_id> --no-report` (`--no-report` skips the scoring of the whole spec that `run` otherwise does after every job; the spec is reported once, after its cells): one cell per job, in the order each spec lists its cells, the MGSM spec before the FLORES+ spec (checkpoint 1) or `nemo-b-mgsm11` before `nemo-b-mgsm11-l2r` (checkpoint 2). Before you launch a cell, project its cost:
  - `hours(cell) = samples(cell) × seconds per sample / 3600`; the samples are the cell's total in `bench.py plan` minus the ones already done (a cell has 400 MGSM samples, 1,924 FLORES+ samples, 1,800 samples per spec of checkpoint 2);
  - seconds per sample: for AR and PARD on MGSM at the chosen batch size, the smoke's value (`results/nemotron/smoke/report.md` §3, which includes no model load); from your first finished cells on, your own value: the cell job's `elapsed=` seconds in RUNLOG.md over the samples it decoded (decode time plus the model load; with `--no-report` it holds no scoring). For a decoder, benchmark or language set not timed yet, use the highest seconds per sample measured so far for the same benchmark and label it "extrapolated"; the smoke's seconds per sample come from MGSM items (512 new tokens); unless its report holds FLORES+ timings (128 new tokens), use before your first finished FLORES+ cell the highest MGSM value times 128 / 512, also "extrapolated" [hypothesis: the cost scales with the token cap];
  - the cell fits if `counted hours + hours(cell) + reserve ≤ cap`. If it does not, do not launch it and do not launch any later cell of the checkpoint (drop whole cells from the end of the order; never cut items, and never skip a cell to run a later, cheaper one). Write each dropped cell in "Absent cells" with the projection that dropped it.

| Checkpoint | Content (L4-hours estimated in the design §11, a hypothesis) | Cap |
|---|---|---|
| 1 | Experiment A: 5 decoders × MGSM (400 samples) and FLORES+ (1,924) (0.8–2.7) | 5.5 (decided: Ciro, 2026-11-28: about 2.4 times the smoke-based estimate of ~2.2 L4-hours) |
| 2 | Experiment B: AR and PARD × 9 languages × 200 MGSM problems (0.9–3.1); L2R in the same 9 languages only if `L2R_DECISION.md` says so (+0.7–2.4) | 8.5 (decided: Ciro, 2026-11-28: about 2.4 times the smoke-based estimate of ~2.3 L4-hours, +1.3 if L2R runs) |

**Launch rules**
- Run one checkpoint per launch: the first one whose output folder has no `DONE` file.
- GPU jobs run one at a time through `job.sh`: it refuses a second `--gpu` start while one is running, and a GPU command without `--gpu`.
- Start checkpoint 1 only if `results/nemotron/smoke/HUMAN_APPROVED` exists. Start checkpoint 2 only if the folder of checkpoint 1 contains a `HUMAN_APPROVED` file and an `L2R_DECISION.md` file that holds exactly one directive line: `l2r: run` or `l2r: skip` (lowercase, alone on its line, nothing else on it; no other line of the file starts with `l2r:`). If either file is missing, or the decision file has both directives, neither, or any other value, write one line saying so and exit. `run.sh` checks the same files and the same format before it starts you, and you check them again (Grep `l2r:` in the file).
- The humans write `HUMAN_APPROVED` only after three checks: the measured cost fits what remains, they audited the work, and the partial tables are already valuable and verified.

**Ending a checkpoint**
- End every checkpoint in this order:
  1. write its results;
  2. write its measured cost and a projection of each remaining checkpoint's cost from the throughput you measured;
  3. checkpoint 1 only: verify the L2R-gate evidence (the section "Before DONE" of checkpoint 1). If it is missing, do not write `DONE`: say so in RESULT.md and stop;
  4. write `DONE`;
  5. stop.
- A cell is **complete** when `bench.py status` shows all its expected samples done and every execution check this prompt requires of it passed (the preflight tests, the L2R check for an L2R cell, the provenance rule below). A measurement of a complete cell is reported with the validation status of its metric (see "Validation status of the metric"), never left out because that status is "unvalidated". "Absent" is only for a measurement that does not exist: a cell not run, dropped, partial or failed, or a table whose input does not exist.
- Report every failure as either "model/harness" (code, numerics, memory, the VM) or "spec" (this prompt is wrong, ambiguous or infeasible), with the evidence.

# Models and execution

**Nemotron-Labs-Diffusion-3B**, bf16, greedy, seed 0, stop at `<|im_end|>` (id 11), trace top-K 5.
- Diffusion key `nemotron-labs-diffusion-3b`, all `co-reveal`:
  - L2R: `threshold-prefix` at τ = 1.0;
  - PARD: `threshold-prefix` at τ = 0.9;
  - `top-k` with k = 2 and k = 4.
- AR key `nemotron-labs-diffusion-3b-ar`: the same weights decoded causally, one token per forward.
- **Forward passes of a row at batch > 1:** the forwards of its own trace while it was unfinished, by role: prefill, decode and commit (`nfe_prefill`, `nfe_decode`, `nfe_commit` in items.csv; `nfe_total` is their sum). The batch runs on after a row has finished (finished rows `keep`), so the batch's forward count is larger.
- **What T2 computes** (the definitions of the code, `analysis/items.py` and `analysis/nemotron.py` `t2_speed`; they replace the ones this prompt had before and they are the ones the humans read). Each value is the cell's mean or pooled ratio over its items with a bootstrap interval over pairs:
  - `tokens_per_forward`: for each item, `n_content / nfe_to_last_content`, then the mean over the items. `n_content` = the tokens before the first stop token. `nfe_to_last_content` = the number of forwards of the row's trace (prefill, decode and commit alike) up to and including the forward that revealed its last content token. So a prefill that reveals content counts in this denominator, and forwards after the last content token do not.
  - `forwards_per_token`: the pooled ratio of the same two counts (sum of `nfe_to_last_content` over the sum of `n_content`).
  - `forwards_per_word`: for each item, (decode + commit) forwards of the whole row (`nfe_gen`, prefill left out) over its output words (`out_words`: the `\p{L}+` words, or the `broken_words@2` word in bn and te, of the output before the first stop token; FLORES+: the first line only), then the mean over the items that have words. It is empty in ja, th and zh. The numerator counts all of the row's decode and commit forwards, so it is not the same count as the denominator of `tokens_per_forward`: do not equate the two.
  - `nfe_total`: the mean over items of the row's total forwards, prefill included.
  - Prefill forwards are not part of forwards per word; they are in `nfe_total` and in the items.csv column `nfe_prefill`, which T2 does not tabulate. Report them in RESULT.md as "not tabulated by the report (humans' analysis)".
  - The batch's forward passes (`totals.batch.batch_fwd` in each sample's `result.json`) are one number per batch that every row of that batch repeats: take it once per batch (the batch is `totals.batch.batch_index`), never sum it over rows. T2 does not tabulate it. Report it per cell only if you can read it with Grep, for example `grep -h -o '"batch_index": [0-9]*, "slot": [0-9]*, "finished_rows": "keep", "batch_fwd": [0-9]*' runs/<run_id>/samples/*/result.json`, keeping one line per `batch_index`; else list it absent with the reason "not tabulated by the report (humans' analysis)". The difference between a batch's forwards and one row's `nfe_total` is a number of forwards that the batch ran after that row had finished. It is not elapsed time (the forwards of a batch do not cost the same), so label it "forwards", never "waiting time".
- **Finished rows.** `keep` (finished rows stay in the batch, inert) for every cell.

**Batching** (from the smoke, Task 10; the humans fill it before the first launch):
- Batching mode: `padded` (the default of the spec key `batching`; decided: Ciro, 2026-11-28, from the smoke: `results/nemotron/smoke/report.md`).
- Batch size B: 32 for every cell, diffusion and AR (decided: Ciro, 2026-11-28, from the smoke's memory check, seconds per sample, quality and agreement at B = 32).
- Every spec must carry exactly this mode and B. Before the first GPU job, check it in each spec you will run; if a spec differs, that is a spec failure: write RESULT.md and COST.md and stop without `DONE`.
- Record the batch of every cell. Do not sweep batch sizes: the smoke already did.

# Data

| Benchmark | Set | Cap | Main items per language | Checkpoint |
|---|---|---|---|---|
| MGSM | native CoT, 0-shot, 250 items, es and en | the spec's `max_new_tokens` (512) | 200 | 1 |
| FLORES+ | devtest, 1012 sentences, stripped of leading whitespace and then cut at the first newline (OD-74). en→es is the Spanish condition; es→en is the English condition | the spec's `max_new_tokens` (128, the experiment 1 FLORES+ value) | 962 | 1 |
| MGSM, 9 more languages | `mgsm11-cot-0shot`: bn, de, fr, ja, ru, sw, te, th, zh, selected by the spec key `langs` (es and en come from checkpoint 1) | the spec's `max_new_tokens` (512) | 200 | 2 |

- These are the same items as experiment 1 in es and en, and the same 200 problems in every language.
- The 50 pilot items per benchmark and language stay out of the main analysis.
- Never change `max_new_tokens`, the dataset files or the item lists. Never pass `--limit` to `bench.py run`: on batched cells it keeps the longest prompts and breaks the pairs.
- FLORES+ is gated on Hugging Face. The launcher refuses checkpoint 1 without the exact built files `datasets/mgsm-cot-0shot-v1-main.jsonl` and `datasets/gated/flores-plus-devtest-v1-main.jsonl`, and checkpoint 2 without `datasets/mgsm11-cot-0shot-v1-main.jsonl` and checkpoint 1's `results/nemo-a-mgsm/items.csv` (the MGSM rows of es and en that the curve and the L2R-gate rows use; checkpoint 1's FLORES+ rows are optional there). If a dataset file goes missing during a run, report its cells as absent, with that reason.
- If the cap forces fewer cells, drop whole cells from the end of the checkpoint's order, by the projection rule of "Budget and checkpoints". Do not cut items.

# Decision and statistics

**No decision is yours.** Everything you deliver is descriptive and you assign no labels. The predictions P1–P5, their contrasts (table T6 of the design §7) and the L2R condition are read by the humans from your outputs (`scripts/nemotron_report.py`, preregistration). The L2R condition reads the T6 rows with `comparison` = `L2R -> diffusion decoder, same weights (Nemotron)`, `decoder` = `PARD t=0.9`, `benchmark` = `mgsm`, per language. Report the predictions and the condition absent with the reason "humans' analysis, preregistration"; copy the T6 table the tool writes, and read nothing from it.

**Word breaks.** Word breaks per 100 scored words = non_word + splice of `broken_words@2`, pooled over the cell's items; duplicates are not word breaks. Use a Zipf threshold of 1.5 as primary and 2.0 as sensitivity. Do not tune it. Duplicates are reported apart: repetition (duplicates per 100 words).

**Validation status of the metric**
- The word-break metric carries a validation status per language: "unvalidated" until human labels exist.
- It becomes "validated" only if table 36 of experiment 1 shows precision ≥ 0.80 and Cohen's kappa ≥ 0.60 in that language.
- If the labels exist and either value is below its bar, the status is "failed validation" and the value is exploratory.
- Every language other than Spanish and English is "unvalidated" in this experiment: no labels are planned for them.
- The status is a label that travels with the value; it is never a reason to leave the value out. Report every measured word-break value with "unvalidated" (or the status the labels give), and say so in RESULT.md.
- The MGSM score by the final-answer extractor is also unvalidated against human labels (see "Reusable machinery"): report it as the primary score with that label. The flexible-extract secondary column is reported as it is, with the smoke's finding that it misreads Nemotron's closing LaTeX (a measured fact of the smoke, not a result of yours).

**Quality** is descriptive: report scores with intervals only. The scores you report are T1's: MGSM final-answer exact match (primary; `mgsm_final_correct`), with flexible-extract (`quality_primary`, the experiment 1 scorer) as a secondary column, and corpus chrF++ for FLORES+. You do not rescore anything by hand: both MGSM columns come from `bench.py rows` and `scripts/nemotron_report.py`.

**Intervals.** Percentile bootstrap over the cell's items (pairs), 10,000 resamples, seed 0, within each benchmark. The T1 intervals of record are those of `scripts/nemotron_report.py`; `scripts/table37.py scores` is a cross-check with another RNG stream, so its bounds differ slightly: report the tool's and list the cross-check apart. The paired contrasts (T6) are the tool's output; you compute none by hand.

**Cross-check scales** (`scripts/table37.py scores` writes `<out-dir>/scores.csv`; its rows are keyed by experiment, model key, setting slug and language):
- MGSM: `scores.csv` holds the mean of `quality_primary` (the lm-eval flexible-extract column) on the 0-1 scale, while T1 is in percentage points. Multiply the `score`, `ci95_low` and `ci95_high` of a `scores.csv` MGSM row by 100, then compare them with the `secondary_value`, `secondary_ci_lo` and `secondary_ci_hi` of the matching T1 row (decoder AR, L2R, `PARD t=0.9`, `k=4`, `k=2` = slug `ar-b32`, `ptau1.0-b32`, `ptau0.9-b32`, `k4-b32`, `k2-b32`). The estimates are the same mean, so they must agree; the bounds differ slightly. This cross-check covers only the secondary flexible-extract column: it does not verify the primary final-answer score, so never write that the primary score was cross-checked.
- FLORES+: `scores.csv` holds corpus chrF++ in the same units as T1; compare it with T1's `value`, `ci_lo` and `ci_hi` directly.
- A point-estimate disagreement is a discrepancy: list it in RESULT.md ("Failures") with both values; never resolve it silently.

# Checkpoint 1: experiment A (Spanish and English control)

Cells: {AR, L2R, PARD τ = 0.9, top-k k = 2, top-k k = 4} × {es, en} × {MGSM (200 pairs), FLORES+ (962 pairs)}, specs `configs/experiments/nemo-a-mgsm.yaml` and `configs/experiments/nemo-a-flores.yaml`.

**Order of the work.** The first four steps are the preflight; any failure in them stops the checkpoint: write RESULT.md and COST.md and stop without `DONE`.
1. CPU checks, before any GPU job:
   - Batching and datasets. Run `bench.py plan` on `configs/experiments/nemo-a-mgsm.yaml` and `configs/experiments/nemo-a-flores.yaml` and read the effective settings: every cell shows `batch=32`, and each spec has no `batching:` key, so it takes the default `padded` (open the YAML to confirm). Check that `datasets/mgsm-cot-0shot-v1-main.jsonl` and `datasets/gated/flores-plus-devtest-v1-main.jsonl` exist (`ls`). A spec that differs, or a missing file, is a spec failure.
   - `bench.py plan --check-prompts` on both specs: it must print "no problems". It loads only the tokenizer, from the HF cache or the network.
   - From the two `plan` tables, write down each cell's `cell_id` and `run_id`, in the printed order: AR, L2R, PARD, k = 4, k = 2 (setting slugs `ar-b32`, `ptau1.0-b32`, `ptau0.9-b32`, `k4-b32`, `k2-b32`, each inside its full run id, which ends `-s0`).
2. Download the snapshot: `uv run python scripts/download_models.py nemotron-labs-diffusion-3b` (through `job.sh --gpu`).
3. Load both keys: `uv run python scripts/check_env.py --forward nemotron-labs-diffusion-3b`, then the same with `nemotron-labs-diffusion-3b-ar` (each through `job.sh --gpu`).
4. GPU tests on this VM: `uv run pytest -m gpu tests/gpu/test_nemotron_gpu.py -rA` (through `job.sh --gpu`). `tests/gpu/test_nemotron_gpu.py` has four tests and all four must PASS: the pytest summary in the job's log must read 4 passed, with no failed, skipped or errored test. A skip is not a pass: any skip or failure stops the checkpoint; write its reason (and each skip's reason) in RESULT.md, classified from the reason (weights not loadable, memory, test failure: model/harness).
5. The cells, one at a time (see "Cells one at a time" under "Budget and checkpoints" for the projection and the drop rule). For `configs/experiments/nemo-a-mgsm.yaml` and then `configs/experiments/nemo-a-flores.yaml`, for each of its cells in the order of its plan table:
   - skip the cell if `bench.py status` already shows it complete;
   - project its cost; if it does not fit, drop it and every later cell of the checkpoint;
   - start it: `job.sh start <name> --gpu -- uv run python scripts/bench.py run <spec> --only-cell <cell_id> --no-report` (one cell per job, for example `mgsm-ar`, `mgsm-l2r`, `flores-pard`); set `job.sh note` before you wait; poll with `job.sh wait <name>` until it ends. The L2R cells carry the L2R check below.
   - when it ends with exit 0, confirm with `bench.py status` that the cell shows all its samples. A job that ends with an error or LOST (the VM died): resume the same command under a new job name (the bench skips finished batches), applying the provenance rule of "Commits and resumes".

**L2R check** (every L2R cell, MGSM and FLORES+; the L2R cell is its own job, which is why it is run with `--only-cell`). A correct L2R decode step has exactly one chosen position, the smallest of its candidates: in `steps.jsonl`, `chosen == [min(cand)]` and `why == ["forced_leftmost"]` (`why` is a list in the trace), on the rows with `role` = `decode`; the commit and prefill rows are not checked. Do not run this check by reading the files yourself:
- While the L2R job runs, alternate `job.sh wait <name> --max 300` with `uv run python scripts/check_l2r_trace.py --run-dir runs/<run_id> --langs es en` (the cell's `run_id`; checkpoint 2: `--langs bn de fr ja ru sw te th zh`). A sample appears only when its whole batch is done, so a language can stay `pending` (exit code 3) for a while. A language can also show `no-decode-steps`: its finished samples so far all stopped at prefill, which is a valid stop (the planner made no choice), so the checker skips them and checks the next finished sample of that language; it is not a failure. Stop polling the checker once every language shows `ok` (exit code 0), but keep waiting for the job to finish; or when the job has ended and you have run the check once more.
- On a `FAIL` (exit code 1): run `bash specs/comparison_experiment/worker/job.sh stop <name>` at once; record the language, sample id, forward index and reason in RESULT.md ("Failures", classified model/harness); launch no further GPU job; write RESULT.md and COST.md; do not write `DONE`.
- If the L2R job ended and a language is still `pending` or `no-decode-steps`, that language has no checkable sample: report the L2R cell as not verified (unverifiable), and do not write `DONE`. Only a real violation (`FAIL`) stops the job.
- On a relaunch, for every L2R cell already complete in `bench.py status`, run the checker on its `runs/<run_id>` before accepting the cell or launching a later one: the job may have ended after the previous launch recorded no verdict.

**After each spec** (CPU, each command as a `job.sh start <name> -- <command>` job without `--gpu`, one at a time):
- `bench.py report <spec>` (the default score, summary, paired and report.json of the spec, once), `bench.py score <spec> --metric broken_words@2 --taus 1.5,2.0`, `bench.py aggregate <spec> --metric broken_words@2`, `bench.py rows <spec> --complete-only`.
- Read the `rows` output: it lists the cells it left out (never run, dropped for the cap, or partial). Each one goes to "Absent cells" with its reason. A spec with no complete cell writes no items.csv: it has no rows for the reports.

**Reports** (CPU, through `job.sh` without `--gpu`, after the last cell job of the checkpoint; when the cap dropped cells, the spec's items.csv is the `--complete-only` one):
1. `uv run python scripts/token_cost.py --out-dir results/nemotron/checkpoint-1/tables/token_cost --n-resamples 10000 --seed 0`. T5 is a tokenizer measurement over the 250 parallel MGSM questions of each of the 11 languages and two tokenizers (the 50 pilot questions included); it is not computed on the 200 main generation items, so the "200 main items" rule of "Data" does not describe it.
2. `uv run python scripts/nemotron_report.py --no-figures --out-dir results/nemotron/checkpoint-1/tables/report-<UTC timestamp, from date -u +%Y%m%dT%H%M%SZ> --items <items.csv files> --token-cost results/nemotron/checkpoint-1/tables/token_cost/token_cost.csv` (T1-T6 as CSV; add no `--ref-items`: the experiment 1 items.csv files are not on this VM, so the Qwen to Fast-dLLM v2 family of T6 is empty here). `<items.csv files>`: only the files that exist (`ls`) and that you rebuilt with `rows --complete-only` after the last cell job of their spec: `results/nemo-a-mgsm/items.csv` and `results/nemo-a-flores/items.csv`. If the token-cost job failed, or its CSV does not exist, run the report without `--token-cost`: T5 is then absent with a reason and every other table is written. Never pass a path that does not exist, and never drop the MGSM file because the FLORES+ one is missing: the MGSM tables and the L2R-gate rows of T6 are produced from the MGSM items alone.
3. `uv run python scripts/table37.py scores --items <the same items.csv files> --out-dir results/nemotron/checkpoint-1/tables` (the cross-check of T1's flexible-extract column and of FLORES+; see "Cross-check scales").
If a step fails, report its tables absent with the error and continue with the others.

**Outcome**, per cell and language, descriptive, from the report's CSV files:
- scores with intervals (T1);
- realized tokens per forward, forwards per output word and NFE (T2, with the definitions of "What T2 computes"; forwards per word only where the table has a value, see above);
- word breaks per 100 words (non_word + splice, Zipf τ 1.5; T3), with two supplementary rates read by hand from `results/<exp>/summary_broken_words_v2.csv`: the τ = 2.0 sensitivity (its `non_word_per_100_words` + `splice_per_100_words` on the rows with `tau` 2.0) and the repetition (`duplicate_per_100_words`). These two are point estimates with no interval: the summary's bootstrap bounds are for all broken words, duplicates included, and aggregate counts cannot rebuild a paired resample. Say so next to them, and give no interval for them;
- outputs cut at the token cap, per cell and language (T4);
- the paired differences the tool writes (T6), copied, not read.

**Before DONE (checkpoint 1 only): the L2R-gate evidence.** The humans decide checkpoint 2 from the MGSM rows of T6 that compare PARD τ = 0.9 with L2R, and they cannot decide without them. Use only the `report-<UTC timestamp>` folder of the last `nemotron_report.py` job that ended with exit 0 and was given the accepted `results/nemo-a-mgsm/items.csv` (each invocation writes to a fresh folder, so an older or failed invocation's T6 never counts; if no such job exists, run it again before DONE). Open its `T6_paired_differences.csv` and check, without interpreting any value, that it holds the rows with `comparison` = `L2R -> diffusion decoder, same weights (Nemotron)` (the literal label the CSV writes; the field is quoted in the CSV because it contains a comma), `benchmark` = `mgsm`, `decoder` = `PARD t=0.9`, for `lang` = `es` and for `lang` = `en`, each with `n` = 200 (the full pair count) and a finite `value`, `ci_lo` and `ci_hi` (numbers, not empty, nan or inf). Use Grep on `PARD t=0.9`. If a row is missing or incomplete (the report failed, or the L2R or PARD MGSM cell is not complete), write that in RESULT.md ("Failures", classified by its cause) and do not write `DONE`.

**RESULT.md headline for checkpoint 1:** the MGSM score of each of the five decoders, Spanish / English, with intervals, in one line.

# Checkpoint 2: experiment B (MGSM in nine more languages)

**First, read `results/nemotron/checkpoint-1/L2R_DECISION.md`.** The humans wrote it after reading checkpoint 1, with the paired MGSM PARD − L2R score difference and its 95% interval per language (design §5), read from the T6 file of checkpoint 1 (`T6_paired_differences.csv`, `comparison` = `L2R -> diffusion decoder, same weights (Nemotron)`, `decoder` = `PARD t=0.9`). It holds exactly one directive line, `l2r: run` or `l2r: skip` (see "Launch rules": Grep `l2r:` in it). If the file is missing, or holds both directives, neither, or any other value, write one line saying so and exit without any GPU job.

Cells:
- `configs/experiments/nemo-b-mgsm11.yaml`: AR and PARD τ = 0.9 on bn, de, fr, ja, ru, sw, te, th and zh, 200 problems each.
- `configs/experiments/nemo-b-mgsm11-l2r.yaml`: L2R on the same nine languages, **only** if `L2R_DECISION.md` says `l2r: run`. Otherwise do not run it, and report it absent with the reason "L2R condition not met (L2R_DECISION.md)".

**Order.**
1. CPU first, before any GPU job: `uv run python scripts/fetch_dictionaries.py` (all languages); the batching check above (`bench.py plan` on each spec you will run shows `batch=32` on every cell, and no `batching:` key in the YAML) and the dataset path (`ls datasets/mgsm11-cot-0shot-v1-main.jsonl`); `bench.py plan --check-prompts` on each spec you will run, which must print "no problems". Note each cell's `cell_id` and `run_id` from the plan tables. A spec that differs, or a missing file, is a spec failure: write RESULT.md and COST.md and stop without `DONE`.
2. If the model snapshot is not on this VM (the first load fails for that reason), run the download and `check_env` jobs of checkpoint 1 before the cells. The GPU tests are not repeated here.
3. The cells, one at a time, by the same procedure as checkpoint 1 step 5 (projection, drop rule, `--only-cell` jobs, polling, resume): `nemo-b-mgsm11` in the order its plan table lists them (AR, then PARD) and then, only if `l2r: run`, `nemo-b-mgsm11-l2r` (one L2R cell, with the L2R check above and `--langs bn de fr ja ru sw te th zh`). Drop whole cells from the end of this order when the projection does not fit.

**After each spec** (CPU, as `job.sh start <name> -- <command>` jobs without `--gpu`):
- `bench.py report <spec>`, `bench.py score <spec> --metric broken_words@2 --taus 1.5,2.0`, `bench.py aggregate <spec> --metric broken_words@2`, `bench.py rows <spec> --complete-only` (read the cells it leaves out: each goes to "Absent cells" with its reason). Word breaks exist only for bn, de, fr, ru, sw and te here (plus es and en from checkpoint 1): the scorer skips the ja, th and zh items and prints how many, and their word-break columns are null; report those three absent with that reason. If the scorer fails on the whole spec, report word breaks absent for all nine with the error, and continue.

**Reports** (CPU, through `job.sh` without `--gpu`, at the end):
1. `uv run python scripts/token_cost.py --out-dir results/nemotron/checkpoint-2/tables/token_cost --n-resamples 10000 --seed 0` (T5; a tokenizer measurement over the 250 parallel questions per language, as in checkpoint 1);
2. `uv run python scripts/nemotron_report.py --no-figures --out-dir results/nemotron/checkpoint-2/tables/report-<UTC timestamp, from date -u +%Y%m%dT%H%M%SZ> --items <items.csv files> --token-cost results/nemotron/checkpoint-2/tables/token_cost/token_cost.csv` (T1-T6 as CSV, es and en from checkpoint 1 included). `<items.csv files>`: only those that exist (`ls`) and are complete as of now: `results/nemo-a-mgsm/items.csv` (required; the launcher checked it), `results/nemo-a-flores/items.csv` if it exists, `results/nemo-b-mgsm11/items.csv` if it exists and, if it ran, `results/nemo-b-mgsm11-l2r/items.csv`. Without the token-cost CSV (its job failed), run it without `--token-cost`: T5 is absent with a reason and the other tables are written;
3. `uv run python scripts/table37.py scores --items <the same items.csv files> --out-dir results/nemotron/checkpoint-2/tables` (the cross-check of T1's flexible-extract column and of FLORES+; see "Cross-check scales").

**Outcome**, per cell and language, descriptive, as in checkpoint 1 (T1–T4 and T6 for the nine languages), plus the token cost per language and tokenizer (T5). Forwards per word is empty for ja, th and zh, with the reason in the table's `note` column.

**RESULT.md headline for checkpoint 2:** the MGSM score of AR and PARD per language, with intervals, in one line, and the L2R branch taken.

**What RESULT.md must not say** (both checkpoints). Do not write which prediction a result supports, and do not explain a score by a language's amount of training data: the data tiers are not token counts, and the curve is observational (design §2, anti-goals). Do not call L2R a ceiling.

**Run directories.** List in RESULT.md the run directory of every cell, per benchmark and language. Leave everything under `runs/` in place.

# Plots and tables

Spanish and English always appear side by side. The figures (A1–A3, B1–B3) of the design §7 are rendered by the humans with `scripts/nemotron_report.py` (with matplotlib) after each checkpoint: run it only with `--no-figures` and do not build plots. Report each figure absent in RESULT.md with the reason "humans' report (`scripts/nemotron_report.py`)". You fill T1–T6 as markdown tables from the CSV files that `scripts/nemotron_report.py --no-figures` writes (and the by-hand lines named above); you read no prediction from T6.

# Output contract

Write everything to `results/nemotron/checkpoint-<N>/`:
- `RESULT.md`. The first line is a one-line headline with the key number: the headline its checkpoint section defines.

  Then, in this order, with these section titles: "Tables" (every table filled so far, in markdown), "Plots" (the list, or "none" with the reason), "Deviations and choices", "Absent cells" (each with its reason), "Failures" (each classified as model/harness or spec), "Not reviewed by a human".
- `tables/`: CSV, Markdown or JSON files, each named above or by its script.
- `COST.md`: measured L4-hours per `job.sh` job and for the checkpoint, plus the projection for every remaining checkpoint. Extrapolate a setting you did not measure from the nearest measured one and label it "extrapolated".
- `PROGRESS.md`: one line "HH:MM done / next" every 15 minutes, written by the ticker (`ticker.sh`), not by you. Set its "next" text with `job.sh note "<text>"`.
- `RUNLOG.md`: every job with its start, end and exit code, written by the job wrapper (`job.sh`), not by you.
- `DONE`, written last.

**Other instructions in the repo.** For this run, this prompt also overrides `AGENTS.md`, `CLAUDE.md`, the project skills and code docstrings (for example "agents must never run it" in the GPU tests: you are approved to run `tests/gpu/test_nemotron_gpu.py`, exactly as written here) where they differ (no `git pull`, no research note before code, no vault log or session wrap-up: your output folder is the record).

**Commits and resumes.** Do not commit before `DONE`. After `DONE`, commit only code changes you made (none is expected), never results, then stop. If a resume or a relaunch makes `bench.py run` refuse because the provenance changed (the git SHA or the dirty flag), do not override it by default. Read the SHA recorded in the cell's `runs/<run_id>/manifest.json` (Grep `"sha"`), then run `git diff --name-only <recorded sha> HEAD` and `git status --short`.
- Only if no changed or modified file is under `src/dllm_planners/models/`, `src/dllm_planners/decoding/`, `src/dllm_planners/bench/`, `src/dllm_planners/runs/` or `src/dllm_planners/trace/`, and none is under `configs/`, and the refusal names only the git SHA or the dirty flag (not the dtype, the GPU, or the torch or transformers version), rerun with `--allow-provenance-change` and record in "Deviations and choices" the recorded SHA, the current SHA and the changed files.
- Otherwise do not override it: the cell stays incomplete, with its provenance untouched and its samples on disk, you do not rerun it, and it goes to "Absent cells" with the reason "provenance changed with decoding-relevant code; humans decide". A resume would mix revisions inside one cell: a completed batch is skipped and a regenerated row that differs from its stored output is only logged, not replaced.
- In every case list the git SHA that each cell ran under in "Deviations and choices".

**Where to write things down.** Every choice on an ambiguous rule, every added dependency, every skipped test with its reason and the batch of every cell go into RESULT.md, section "Deviations and choices".

Outside this folder, the bench writes `results/nemo-a-mgsm/`, `results/nemo-a-flores/`, `results/nemo-b-mgsm11/` and `results/nemo-b-mgsm11-l2r/` (`report.json`, `summary.csv`, `paired.csv`, `items.csv`). Leave them where they are and cite their paths in RESULT.md. `RUNLOG.md`, `PROGRESS.md`, `jobs/` and `launch-env.txt` are written by the launcher and wrappers, never by you.

Raw generations and per-step traces go under `runs/` (gitignored) and stay on the disk; the launcher collects your session trace.

Honest partial work is the norm. A cell that was not run, is partial, failed an execution check, or was cut by the cap is listed as absent with its reason. A measured value is never listed as absent for being unvalidated: it is reported with its metric's validation status ("Validation status of the metric"). Every filled cell comes from its own measured runs.
