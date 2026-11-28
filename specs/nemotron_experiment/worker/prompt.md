Work autonomously on the task below. No human is available while a checkpoint runs; humans read your output between checkpoints and relaunch you. Report only measured results and record incomplete work as incomplete. This prompt is the spec, written by the students with their orchestrator. Every rule in it is meant literally. If a rule is ambiguous, take the reading that spends less GPU time, write the choice down, and continue.

You run on a Google Cloud VM with one NVIDIA L4 24 GB, in a clone of the repo `dllm-planners` (masked diffusion LLM "planners", Spanish vs English). This is experiment 2, the Nemotron experiment: checkpoint 1 is experiment A (the Spanish and English control) and checkpoint 2 is experiment B (MGSM in nine more languages). Experiment 1 (Fast-dLLM v2, `results/comparison-final/`) is finished; its cells are references you read, never rerun and never write to.
- **Hard stop.** The humans set a hard stop with `--max-run-duration`, so the VM can die in the middle of a job. Write every result to disk as soon as it exists, and make every job resumable by skipping items already on disk.
- **Network and environment.** Use the network to download the model and datasets and papers. Use the repo's uv environment (`uv sync --locked`, `uv run ...`).
- **Branch.** Put any new code on a new local branch named as AGENTS.md says, with type `exp`, and keep your commits on it. You may commit locally; pushing is denied.
- **Conventions.** Follow AGENTS.md "Claims and evidence" and "Research-code conventions": seed everything, count forward passes inside the loop, and write a manifest for every run.
- **Approval.** Your launch is the humans' approval for this checkpoint's GPU jobs and for downloading Nemotron-Labs-Diffusion-3B (7.76 GB, one snapshot serves both registry keys).
- **Worker and launch.** `WORKER_EXPERIMENT=nemotron bash specs/comparison_experiment/worker/run.sh` starts you (model `claude-opus-5-5`, effort `xhigh`, no fallback model). Start a GPU job only with `bash specs/comparison_experiment/worker/job.sh start <name> --gpu -- <command>`, and poll it with `job.sh wait`. The launcher exported the experiment to every command you run, so `job.sh` writes under `results/nemotron/checkpoint-<N>/` and accepts only this experiment's commands: `scripts/bench.py`, `scripts/check_env.py`, `scripts/download_models.py`, `scripts/batch_agreement.py` and `uv run pytest -m gpu tests/gpu/test_nemotron_gpu.py [-rA]`. CPU commands run directly only from the scripts your `settings.json` allows: `scripts/bench.py` plan, status, score, aggregate, report and rows; `scripts/table37.py scores`; `scripts/nemotron_report.py --no-figures` (the tables T1-T6); `scripts/token_cost.py`, `scripts/batch_agreement.py`, `scripts/build_benchmarks.py`, `scripts/fetch_dictionaries.py`, `scripts/fetch_literature.py`; and the pytest and ruff commands listed there. No arbitrary `python -c`. You cannot create `HUMAN_APPROVED` or `L2R_DECISION.md`: only a human does.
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
  - The per-item results rows (`bench.py rows`), `scripts/nemotron_report.py` (the tables T1-T6 of the design §7 per cell and language, from the items.csv files) and `scripts/table37.py scores` (task score per cell with a percentile 95% interval, a cross-check of T1). Forwards per word is defined only in es, en, de, fr, ru, sw (`\p{L}+` words) and bn, te (the `broken_words@2` word); in ja, th and zh the report leaves it empty with the reason in its `note` column.
- `scripts/bench.py plan|run|status|score|aggregate|report|rows` runs on `configs/experiments/*.yaml`. The specs of this experiment are pre-built and frozen (you cannot edit them): `configs/experiments/nemo-a-mgsm.yaml`, `nemo-a-flores.yaml`, `nemo-b-mgsm11.yaml` and `nemo-b-mgsm11-l2r.yaml`.
- The smoke (`results/nemotron/smoke/report.md` and `report.json`, from `scripts/nemotron_smoke.py`) ran outside the worker before your first launch and a human approved it. It holds the batch-1 parity, the padding tests, the memory check, seconds per sample at each batch size and the saturation check. Read it before checkpoint 1.
- Literature: `literature/README.md`. Fetch PDFs with `uv run python scripts/fetch_literature.py`. Nemotron-Labs-Diffusion is 2607.05722; PARD is 2607.24306.

List every dependency you add, with its version. Do CPU work on the tests' stub models (`tests/support/`) before you spend L4 time on it.

# Budget and checkpoints

- Use the throughput you measure, not estimates, for every projection: take it from the smoke's seconds per sample at the chosen batch size, then from your own finished cells; never from the hours that `bench.py plan` prints (its estimates ignore the batch size).
- Count wall-clock hours of the VM since your launch, summed over every launch of this checkpoint (the start time in each `launch-env.txt` entry to the matching `LAUNCH END` line in RUNLOG.md; for the current launch, to `date -u` now).
- Each checkpoint has its own cap. Start a job only if its projected end fits within that cap.

| Checkpoint | Content (L4-hours estimated in the design §11, a hypothesis) | Cap |
|---|---|---|
| 1 | Experiment A: 5 decoders × MGSM (400 samples) and FLORES+ (1,924) (0.8–2.7) | 5.5 (decided: Ciro, 2026-11-28: about 2.4 times the smoke-based estimate of ~2.2 L4-hours) |
| 2 | Experiment B: AR and PARD × 9 languages × 200 MGSM problems (0.9–3.1); L2R in the same 9 languages only if `L2R_DECISION.md` says so (+0.7–2.4) | 8.5 (decided: Ciro, 2026-11-28: about 2.4 times the smoke-based estimate of ~2.3 L4-hours, +1.3 if L2R runs) |

**Launch rules**
- Run one checkpoint per launch: the first one whose output folder has no `DONE` file.
- GPU jobs run one at a time through `job.sh`: it refuses a second `--gpu` start while one is running, and a GPU command without `--gpu`.
- Start checkpoint 1 only if `results/nemotron/smoke/HUMAN_APPROVED` exists. Start checkpoint 2 only if the folder of checkpoint 1 contains a `HUMAN_APPROVED` file and an `L2R_DECISION.md` file. If either is missing, write one line saying so and exit. `run.sh` checks the same files before it starts you, and you check them again.
- The humans write `HUMAN_APPROVED` only after three checks: the measured cost fits what remains, they audited the work, and the partial tables are already valuable and verified.

**Ending a checkpoint**
- End every checkpoint in this order:
  1. write its results;
  2. write its measured cost and a projection of each remaining checkpoint's cost from the throughput you measured;
  3. write `DONE`;
  4. stop.
- Report every failure as either "model/harness" (code, numerics, memory, the VM) or "spec" (this prompt is wrong, ambiguous or infeasible), with the evidence.

# Models and execution

**Nemotron-Labs-Diffusion-3B**, bf16, greedy, seed 0, stop at `<|im_end|>` (id 11), trace top-K 5.
- Diffusion key `nemotron-labs-diffusion-3b`, all `co-reveal`:
  - L2R: `threshold-prefix` at τ = 1.0;
  - PARD: `threshold-prefix` at τ = 0.9;
  - `top-k` with k = 2 and k = 4.
- AR key `nemotron-labs-diffusion-3b-ar`: the same weights decoded causally, one token per forward.
- **Forward passes of a row at batch > 1:** its decode forwards plus its commit forwards while it was unfinished; prefill forwards are reported apart. Tokens per forward and forwards per output word use (decode + commit) forwards. Report the batch's total forward passes separately; the difference is the time a row waits for the rest of its batch.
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
- FLORES+ is gated on Hugging Face. The launcher refuses to start without the built file `datasets/gated/flores-plus-devtest-v1*.jsonl`; if it goes missing during a run, report its cells as absent, with that reason.
- If the cap forces fewer cells, drop whole cells from the end of the checkpoint's order (below). Do not cut items.

# Decision and statistics

**No decision is yours.** Everything you deliver is descriptive and you assign no labels. The predictions P1–P5, their contrasts (table T6 of the design §7) and the L2R condition are read by the humans from your outputs (`scripts/nemotron_report.py`, preregistration). The L2R condition reads the T6 family "L2R → diffusion decoder, same weights (Nemotron)", row `PARD t=0.9`, benchmark `mgsm`, per language. Report the predictions and the condition absent with the reason "humans' analysis, preregistration"; copy the T6 table the tool writes, and read nothing from it.

**Word breaks.** Word breaks per 100 scored words = non_word + splice of `broken_words@2`, pooled over the cell's items; duplicates are not word breaks. Use a Zipf threshold of 1.5 as primary and 2.0 as sensitivity. Do not tune it. Duplicates are reported apart: repetition (duplicates per 100 words).

**Validation status of the metric**
- The word-break metric carries a validation status per language: "unvalidated" until human labels exist.
- It becomes "validated" only if table 36 of experiment 1 shows precision ≥ 0.80 and Cohen's kappa ≥ 0.60 in that language.
- If the labels exist and either value is below its bar, the status is "failed validation" and the value is exploratory.
- Every language other than Spanish and English is "unvalidated" in this experiment: no labels are planned for them.

**Quality** is descriptive: report scores with intervals only. The scores you report are T1's: MGSM final-answer exact match (primary; `mgsm_final_correct`), with flexible-extract (`quality_primary`, the experiment 1 scorer) as a secondary column, and corpus chrF++ for FLORES+. You do not rescore anything by hand: both MGSM columns come from `bench.py rows` and `scripts/nemotron_report.py`.

**Intervals.** Percentile bootstrap over the cell's items (pairs), 10,000 resamples, seed 0, within each benchmark. The T1 intervals of record are those of `scripts/nemotron_report.py`; `scripts/table37.py scores` is a cross-check with another RNG stream, so its bounds differ slightly: report the tool's and list the cross-check apart. The paired contrasts (T6) are the tool's output; you compute none by hand.

# Checkpoint 1: experiment A (Spanish and English control)

Cells: {AR, L2R, PARD τ = 0.9, top-k k = 2, top-k k = 4} × {es, en} × {MGSM (200 pairs), FLORES+ (962 pairs)}, specs `configs/experiments/nemo-a-mgsm.yaml` and `configs/experiments/nemo-a-flores.yaml`.

**Order of the GPU jobs.**
1. Download the snapshot: `uv run python scripts/download_models.py nemotron-labs-diffusion-3b` (through `job.sh --gpu`).
2. Load both keys: `uv run python scripts/check_env.py --forward nemotron-labs-diffusion-3b`, then the same with `nemotron-labs-diffusion-3b-ar` (each through `job.sh --gpu`).
3. GPU tests on this VM: `uv run pytest -m gpu tests/gpu/test_nemotron_gpu.py -rA` (through `job.sh --gpu`). A skipped test is not a pass: report every skip with its reason. A failure is a harness failure: write RESULT.md and COST.md and stop without `DONE`.
4. `bench.py plan --check-prompts` on both specs (CPU), and the batching check above.
5. `bench.py run configs/experiments/nemo-a-mgsm.yaml`, then `bench.py run configs/experiments/nemo-a-flores.yaml`, each through `job.sh --gpu`, one at a time. Cells run in the order each spec lists them (AR, L2R, PARD, k = 4, k = 2): if the cap would cut a job, drop whole cells from the end of that order, MGSM before FLORES+.

**L2R check.** After the first finished L2R sample in each language, read its `steps.jsonl`. Every decode step (every row of `steps.jsonl` with `role` = `decode`; the commit and prefill rows are not checked) must have exactly one chosen position, the smallest of `cand`, with `why` = `forced_leftmost`. If not, stop: it is a model/harness failure, and no further L2R cell runs.

**After each spec** (CPU):
- `bench.py score --metric broken_words@2 --taus 1.5,2.0`, `bench.py aggregate --metric broken_words@2`, `bench.py rows`.
- At the end (both specs finished, or as many as ran):
  1. `uv run python scripts/token_cost.py --out-dir results/nemotron/checkpoint-1/tables/token_cost` (CPU, tokenizers only; the report needs its CSV);
  2. `uv run python scripts/nemotron_report.py --no-figures --out-dir results/nemotron/checkpoint-1/tables/report --items results/nemo-a-mgsm/items.csv results/nemo-a-flores/items.csv --token-cost results/nemotron/checkpoint-1/tables/token_cost/token_cost.csv` (T1-T6 as CSV; add no `--ref-items`: the experiment 1 items.csv files are not on this VM, so the Qwen to Fast-dLLM v2 family of T6 is empty here);
  3. `uv run python scripts/table37.py scores --items results/nemo-a-mgsm/items.csv results/nemo-a-flores/items.csv --out-dir results/nemotron/checkpoint-1/tables` (the cross-check of T1's flexible-extract column and of FLORES+).
  If a step fails, report its tables absent with the error and continue with the others.

**Outcome**, per cell and language, descriptive, from the report's CSV files:
- scores with intervals (T1);
- realized tokens per forward, forwards per output word and NFE (T2; forwards per word only where the table has a value, see above);
- word breaks per 100 words (non_word + splice, Zipf τ 1.5; T3), with the 2.0 sensitivity and the repetition (duplicates per 100 words) by hand arithmetic from `summary_broken_words_v2.csv`;
- outputs cut at the token cap, per cell and language (T4);
- the paired differences the tool writes (T6), copied, not read.

**RESULT.md headline for checkpoint 1:** the MGSM score of each of the five decoders, Spanish / English, with intervals, in one line.

# Checkpoint 2: experiment B (MGSM in nine more languages)

**First, read `results/nemotron/checkpoint-1/L2R_DECISION.md`.** The humans wrote it after reading checkpoint 1, with the paired MGSM PARD − L2R score difference and its 95% interval per language (design §5), read from the T6 file of checkpoint 1 (`T6_paired_differences.csv`, family "L2R → diffusion decoder, same weights (Nemotron)", row `PARD t=0.9`). It holds exactly one line `l2r: run` or `l2r: skip`. If the file is missing, or holds neither line, write one line saying so and exit without any GPU job.

Cells:
- `configs/experiments/nemo-b-mgsm11.yaml`: AR and PARD τ = 0.9 on bn, de, fr, ja, ru, sw, te, th and zh, 200 problems each.
- `configs/experiments/nemo-b-mgsm11-l2r.yaml`: L2R on the same nine languages, **only** if `L2R_DECISION.md` says `l2r: run`. Otherwise do not run it, and report it absent with the reason "L2R condition not met (L2R_DECISION.md)".

**Order.** CPU first: `uv run python scripts/fetch_dictionaries.py` (all languages), `bench.py plan --check-prompts` on each spec you will run, and the batching check above. Then the jobs `nemo-b-mgsm11` and, if it runs, `nemo-b-mgsm11-l2r`, through `job.sh --gpu`, one at a time. Inside `nemo-b-mgsm11`, cells run in the order the spec lists them (AR, then PARD). If the cap would cut a job, drop whole cells from the end of this order.

**After each spec** (CPU):
- `bench.py score --metric broken_words@2 --taus 1.5,2.0`, `bench.py aggregate --metric broken_words@2`, `bench.py rows`. Word breaks exist only for bn, de, fr, ru, sw and te here (plus es and en from checkpoint 1): the scorer skips the ja, th and zh items and prints how many, and their word-break columns are null; report those three absent with that reason. If the scorer fails on the whole spec, report word breaks absent for all nine with the error, and continue.
- At the end:
  1. `uv run python scripts/token_cost.py --out-dir results/nemotron/checkpoint-2/tables/token_cost` (T5);
  2. `uv run python scripts/nemotron_report.py --no-figures --out-dir results/nemotron/checkpoint-2/tables/report --items <every Nemotron items.csv that exists: results/nemo-a-mgsm, results/nemo-a-flores, results/nemo-b-mgsm11 and, if it ran, results/nemo-b-mgsm11-l2r, each as <folder>/items.csv> --token-cost results/nemotron/checkpoint-2/tables/token_cost/token_cost.csv` (T1-T6 as CSV, es and en from checkpoint 1 included);
  3. `uv run python scripts/table37.py scores --items <the checkpoint 2 items.csv files> --out-dir results/nemotron/checkpoint-2/tables` (the cross-check of T1's flexible-extract column and of FLORES+).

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

**Commits and resumes.** Do not commit before `DONE`. After `DONE`, commit only code changes you made (none is expected), never results, then stop. If you must relaunch and `bench.py run` refuses to resume because the git SHA changed, rerun it with `--allow-provenance-change` and record that as a deviation.

**Where to write things down.** Every choice on an ambiguous rule, every added dependency, every skipped test with its reason and the batch of every cell go into RESULT.md, section "Deviations and choices".

Outside this folder, the bench writes `results/nemo-a-mgsm/`, `results/nemo-a-flores/`, `results/nemo-b-mgsm11/` and `results/nemo-b-mgsm11-l2r/` (`report.json`, `summary.csv`, `paired.csv`, `items.csv`). Leave them where they are and cite their paths in RESULT.md. `RUNLOG.md`, `PROGRESS.md`, `jobs/` and `launch-env.txt` are written by the launcher and wrappers, never by you.

Raw generations and per-step traces go under `runs/` (gitignored) and stay on the disk; the launcher collects your session trace.

Honest partial work is the norm. A cell that was not run, not validated, or cut by the cap is listed as absent with its reason. Every filled cell comes from its own measured runs.
