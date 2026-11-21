Work autonomously on the task below. No human is available while a checkpoint runs; humans read your output between checkpoints and relaunch you. Report only measured results and record incomplete work as incomplete. This prompt is the spec, written by the students with their orchestrator. Every rule in it is meant literally. If a rule is ambiguous, take the reading that spends less GPU time, write the choice down, and continue.

You run on a Google Cloud VM with one NVIDIA L4 24 GB, in a clone of the repo `dllm-planners` (masked diffusion LLM "planners", Spanish vs English).
- **Hard stop.** The humans set a hard stop with `--max-run-duration`, so the VM can die in the middle of a job. Write every result to disk as soon as it exists, and make every job resumable by skipping items already on disk.
- **Network and environment.** Use the network to download models and datasets, the official Fast-dLLM code and papers. Use the repo's uv environment (`uv sync --locked`, `uv run ...`).
- **Branch.** Put any new code on a new local branch named as AGENTS.md says, with type `exp`, and keep your commits on it. You may commit locally; pushing is denied.
- **Conventions.** Follow AGENTS.md "Claims and evidence" and "Research-code conventions": seed everything, count forward passes inside the loop, and write a manifest for every run.
- **Approval.** Your launch is the humans' approval for this checkpoint's GPU jobs and for downloading the three models below.
- **Worker and launch.** `specs/comparison_experiment/worker/run.sh` starts you (model `claude-opus-5-5`, effort `xhigh`, no fallback model). Start a GPU job only with `bash specs/comparison_experiment/worker/job.sh start <name> --gpu -- <command>`, and poll it with `job.sh wait`. CPU commands run directly only from the scripts your `settings.json` allows: `scripts/bench.py` plan, status, score, aggregate, report, rows and export-annotation; `scripts/fertility.py`, `scripts/annotation_sheet.py`, `scripts/table37.py`, `scripts/smoke_ratio.py`, `scripts/batch_agreement.py`, `scripts/word_rule_agreement.py`, `scripts/build_benchmarks.py`, `scripts/fetch_dictionaries.py`, `scripts/fetch_lid.py`, `scripts/fetch_literature.py`; and the pytest and ruff commands listed there. No arbitrary `python -c`. You cannot create `HUMAN_APPROVED`: only a human does.
- **Precedence.** Where this prompt and `specs/comparison_experiment/spec-final/` disagree, this prompt wins. Use spec-final only for the definitions this prompt points to.

# Reusable machinery (read it before writing your own)

The harness was built and tested on CPU before your first launch. Use it; do not rewrite it.
- If a piece is missing or fails its tests, that is a model/harness failure. Report it with the evidence.
- Small fixes on your `exp` branch are allowed only if the tests pass; record each one as a deviation.

- `ARCHITECTURE.md`: codemap and invariants. One loop per execution mode owns the forward pass and the forward-pass counter (`decode()` at batch 1, `decode_batch()` for the batched decoder). All planners are identical at one token per step. Every AR `generate` call passes `use_model_defaults=False`.
- `configs/models.yaml`: pinned revisions for `fast-dllm-v2-7b`, `llada-8b-instruct` and `qwen2.5-7b-instruct-ar`, plus the AR prompt routes. Qwen gets Fast-dLLM v2's rendered prompt ids with stop `[151645]`.
- `src/dllm_planners/decoding/loop.py` `decode()`: batch 1. LLaDA runs through it.
  - Count rules are in `decoding/planners/count.py`; grouping rules are in `decoding/planners/grouping.py`.
  - The word map is in `tokenization/words.py` (`WordMap`). The rule that assigns a masked candidate to a word is R3 in `tokenization/predicted_words.py` (`word_ids`, OD-51, decided 2026-11-08).
- The batched Fast-dLLM v2 decoder: `decode_batch()` in `src/dllm_planners/decoding/batch_loop.py`, driven through `load_fast_dllm_v2_batch` in `src/dllm_planners/models/fast_dllm_v2_batch.py`. It is built on the official `batch_sample` (https://github.com/NVlabs/Fast-dLLM, `v2/generation_functions.py`, `use_block_cache=True`).
  - It supports these count rules: `threshold` (the official rule), `top-k` (exactly k tokens per step inside the active sub-block) and PARD (threshold on the leftmost contiguous accepted prefix, 2607.24306 §4).
  - It supports these grouping arms: `co-reveal`, `one-per-word`, `random-paced`, no-adjacent-pair and the shifted-boundary placebo.
  - It records, for every token, the forward pass that revealed it, and the forward passes per row.
  - The rule that assigns a masked position to a word is R3 in `tokenization/predicted_words.py` (decided 2026-11-08; its docstring has the definition and the evidence).
  - `tests/support/official_v2_batch.py` is a verbatim transcription of the official `batch_sample` (one marked patch); `tests/support/official_v2.py` is the verbatim oracle of the official batch-1 generate. Neither is edited to make a test pass.
- Batched AR decoding with HF `generate` that keeps its outputs: `src/dllm_planners/models/ar_generate.py` and `speed/batching.py` (PR #21).
- Datasets and scoring (PRs #17 and #19):
  - Converters for MGSM, FLORES+ and IFEval/IFEval_es, with paired es/en ids and a pilot-split field.
  - Scorers: MGSM flexible-extract exact match, FLORES+ corpus chrF++ (outputs stripped of leading whitespace, then cut at the first newline: OD-74), IFEval prompt-level strict. `broken_words@2` cuts FLORES+ items the same way (stamp `letters+nlcut`).
  - `broken_words@2` for es and en with the spec-final §2.6 subtypes.
  - The 10,000-resample paired bootstrap (seed 0, strata by benchmark) and the pooled contrast (`analysis/contrasts.py`, `analysis/table37.py`).
  - The per-item results rows.
  - MMLU-ProX and Dream code in those PRs is not used.
- `scripts/bench.py plan|run|status|score|report|export-annotation` runs on `configs/experiments/*.yaml`. `max_new_tokens` is set per spec, so write one spec per benchmark. Table scripts: `scripts/fertility.py` (35), `scripts/annotation_sheet.py` (the table 36 sheet), `scripts/table37.py` (37), `scripts/smoke_ratio.py` (40 and 43). No plot renderer exists on main (see Plots and tables).
- `src/dllm_planners/speed/ar.py` and `speed/dllm.py`, `scripts/speed_ar.py` and `scripts/speed_dllm.py` (wall clock; scopes `ar-only` and `dllm-batched`), `scripts/batch_agreement.py` (check d), `scripts/word_rule_agreement.py` (R3 noise check), `scripts/check_env.py --forward <key>`, GPU parity tests in `tests/gpu/` (`uv run pytest -m gpu`; `tests/gpu/test_batch_v2_gpu.py` for the batched decoder), and the L4 setup in `vault/55-runbooks/runbook-gcp-l4.md`.
- spec-final `spec.md`:
  - §2.2: benchmarks, n, token caps, scoring, and the 50-item pilot split held out.
  - §2.6: definition of a word; broken words per 100 words with non-word, splice and duplicate subtypes; tokens per word.
  - §2.7: paired item bootstrap.
  - §2.8: smallest-detectable-effect formula.
  - §6.0: definitions of the grouping arms.
- spec-final `shells.md`: layouts T0.1, F3a.1, F3a.2, F3b.1, T3b.1 and T3b.2. spec-final `preregistration.md`: Q3a.2.
- Literature: `literature/README.md`. Fetch PDFs with `uv run python scripts/fetch_literature.py`. Fast-dLLM v2 is 2509.26328; batch effects are in 2510.18480 and 2510.04146; PARD is 2607.24306.

List every dependency you add, with its version. Do CPU work on the tests' stub models (`tests/support/`) before you spend L4 time on it.

# Budget and checkpoints

- The ceiling is 197 L4-hours, estimated at batch 1, against about 270 available. The experiments were sized to fit it.
  - Fast-dLLM v2 and Qwen run at the global batch, so the real cost should be well below the ceiling.
  - Use the throughput you measure, not these estimates, for every projection: take it from the smoke and pilot throughput at the global batch, never from the hours that `bench.py plan` prints (its estimates ignore the batch size: tier B).
  - Before your first measurement, project with the throughput measured on this VM on 2026-11-09 (`vault/30-experiments/2026-11-09-vm-prelaunch-checks.md`; MGSM Spanish, 16 items, cap 256, one repeat, τ = 0.9): Fast-dLLM v2 24.2 / 75.9 / 83.8 tokens per second at batch 1 / 8 / 16, Qwen2.5-7B 16.7 / 92.6 / 162.5. These are rough; replace them with your own as soon as the smoke has run. The lack of a measurement is never a reason not to start a checkpoint-0 job.
- Count wall-clock hours of the VM since your launch, summed over every launch of this checkpoint (the start time in each `launch-env.txt` entry to the matching `LAUNCH END` line in RUNLOG.md; for the current launch, to `date -u` now).
- Each checkpoint has its own cap. Start a job only if its projected end fits within that cap.

| Checkpoint | Content (L4-hours, ceiling at batch 1) | Cap |
|---|---|---|
| 0 | L4 checks and memory check; decoder validation; pilot (k = 1, k = 4, τ = 0.9) and power recompute (9–11); latency smoke (≤ 5) | 16 |
| 1 | k sweep of Fast-dLLM v2 (63); τ = 0.9 cell (13–30); LLaDA control (5.8) | 99 |
| 2 | grouping arms at k = 2 (E3b), MGSM and IFEval, Spanish and English (projected 10–15 at batch 16 from checkpoint 1's COST.md) | 36.8 |
| 3 | frontier of `one-per-word` and `random-paced` at k = 4 and 8; PARD; AR anchor, Qwen only (projected 9–22 at batch 16 from checkpoints 1 and 2's COST.md) | 45.5 |
| 4 | issue #27, planner vs model: L2R on MGSM, FLORES+ and IFEval; PARD on FLORES+; PARD replicate on MGSM; PARD on IFEval only if the replicate differs (projected 5.1, or 7.0 with the rerun, from checkpoints 1 and 3's COST.md) | 20 |

**Launch rules**
- Run one checkpoint per launch: the first one whose output folder has no `DONE` file.
- GPU jobs run one at a time through `job.sh`: it refuses a second `--gpu` start while one is running, and a GPU command without `--gpu`.
- Start checkpoint N > 0 only if the folder of checkpoint N − 1 contains a `HUMAN_APPROVED` file. If it does not, write one line saying so and exit. `run.sh` checks the same file before it starts you, and you check it again.
- The humans write `HUMAN_APPROVED` only after three checks: the measured cost fits what remains, they audited the work, and the partial tables (and plots, once a renderer exists) are already valuable and verified.

**Ending a checkpoint**
- End every checkpoint in this order:
  1. write its results;
  2. write its measured cost and a projection of each remaining checkpoint's cost from the throughput you measured;
  3. write `DONE`;
  4. stop.
- Report every failure as either "model/harness" (code, numerics, memory, the VM) or "spec" (this prompt is wrong, ambiguous or infeasible), with the evidence.

# Models and execution

**Fast-dLLM v2 7B** (`fast-dllm-v2-7b`) is the main model.
- Settings: block 32, sub-block 8, sub-block cache on (`use_block_cache=True`), greedy, stop at `<|im_end|>`.
- Decode with the batched decoder above. Count rules:
  - `top-k` with k ∈ {1, 2, 4, 8};
  - `threshold` with τ = 0.9;
  - PARD (checkpoints 3 and 4; nothing to do for it in checkpoints 0–2) at its official configuration for Fast-dLLM v2 (2607.24306 §5). Read the paper and use its stated value; τ = 0.9 is expected. Write down the value you used.
  - L2R (checkpoint 4 only): the same rule, `threshold-prefix`, at τ = 1.0. It reveals exactly one token per step, the leftmost masked position of the active sub-block.
- **Forward passes of a row at batch > 1:** its decode forwards (the forward passes in which that row still had a masked position in its active sub-block) plus its commit forwards (the commits of its generation blocks while it was unfinished). Forward passes per output word (plot 33, tables 40 and 42) use (decode + commit) forwards over output words as the headline, with decode-only forwards per word printed beside it; prefill forwards are reported apart. Tokens per forward use the same denominator. Report the batch's total forward passes separately; the difference is the time a row waits for the rest of its batch.
- **Finished rows.** `keep` (finished rows stay in the batch, inert, as in HF `generate`) is the primary setting. `drop` (the official removal) runs only as the sensitivity row of table 40, with its keep-vs-drop token agreement (`scripts/batch_agreement.py --keep-vs-drop`).

**Batch size**
- One global batch for every Fast-dLLM v2 and Qwen run: 16 if the checkpoint 0 memory check passes, otherwise 8.
- Record the batch of every cell.
- Do not sweep batch sizes except in the latency smoke.

**LLaDA-8B-Instruct** (`llada-8b-instruct`) is only a family control. It has no KV cache in this harness.
- It runs at batch 1 through the existing loop and `scripts/bench.py`, as the `LL-k` cell of spec-final §2.1: block equal to the token cap, k tokens per step, low-confidence order, greedy.
- EOS-confidence suppression is on for MGSM. For FLORES+, use the model default and record it.
- Runs: k = 1 and k = 4, Spanish and English, MGSM and FLORES+.
- Items: 25% of each benchmark's main-analysis items, drawn at random with seed 0, with the same item ids in both languages. That is 50 MGSM items and 240 FLORES+ sentences. The 25% is arbitrary.
- LLaDA is there to detect large differences from Fast-dLLM v2.

**AR model:** Qwen2.5-7B-Instruct (`qwen2.5-7b-instruct-ar`) only.
- Greedy, HF `generate` with KV cache, at the global batch, with the prompt route and stop from `configs/models.yaml`.
- It serves only the anchor table and the AR side of the latency smoke. The dLLM vs AR comparison comes from the literature.

# Data

**Benchmarks:** MGSM, FLORES+ and IFEval, in Spanish and English, with the protocol of spec-final §2.2.

| Benchmark | Set | Cap | Main items per language |
|---|---|---|---|
| MGSM | native CoT, 0-shot, 250 items | 512 | 200 |
| FLORES+ | devtest, 1012 sentences, stripped of leading whitespace and then cut at the first newline (OD-74). en→es is the Spanish condition; es→en is the English condition | 128 | 962 |
| IFEval / IFEval_es | 541 prompts | 1280 | 491 |

- IFEval runs only on Fast-dLLM v2 and Qwen.
- The 50 pilot items per benchmark and language stay out of the main analysis.
- FLORES+ is gated on Hugging Face. The launcher refuses to start without the built file `datasets/gated/flores-plus-devtest-v1*.jsonl`; if it goes missing during a run, report its cells as absent, with that reason.
- If the cap forces fewer items in checkpoints 1–3, cut items evenly across benchmarks and keep every benchmark and the es/en pairs. In checkpoint 0 no item is cut (see Checkpoint 0).

# Decision and statistics

**The decision metric.** The paper's decision rests only on word breaks per 100 scored words (Ciro, 2026-11-10, after the checkpoint 0 pilot): word breaks = non_word + splice of spec-final §2.6, pooled over the cell's items; duplicates are not word breaks. The rate covers Spanish and English. Use a Zipf threshold of 1.5 as primary and 2.0 as sensitivity. Do not tune it. Duplicates are reported apart and never enter the label: repetition (duplicates per 100 words) and a loop-sample rate (share of samples whose duplicates are at least 15% of their words), both descriptive, from `table37.py table` (`table37_descriptive.csv`). IFEval items whose instructions ask for a response language other than the item's own (`language:response_language`) are left out of the word-break metric, with their pair, and the excluded ids are printed (`table37_excluded.csv`). The old metric (all subtypes pooled) stays available as a sensitivity: `scripts/table37.py ... --metric all`.

**Validation status of the metric**
- Table 37 carries a validation status per language: "unvalidated" until human labels exist.
- It becomes "validated" only if table 36 shows precision ≥ 0.80 and Cohen's kappa ≥ 0.60 in that language.
- If the labels exist and either value is below its bar, the status is "failed validation" and the label is exploratory.
- Recall is not estimated: the sheet is not designed for it.

**Quality** is a guard and is descriptive: report scores with intervals only. The only label in the whole deliverable is table 37's. The τ = 0.9 cell, the smoke's Spanish vs English comparison and the E3b arms are descriptive.

**Decision contrast (table 37).** For Fast-dLLM v2 at k = 4, take the rise in word breaks per 100 words from k = 1 to k = 4 (the spec-final Q3a.2 contrast, on the word-break metric above).
- Report Spanish minus English, pooled over MGSM, FLORES+ and IFEval.
- Pool across benchmarks for word breaks, which have the same unit everywhere: the rate is taken over the union of the items (100 × word breaks over words). Print the per-benchmark contrasts beside the pooled one; report scores per benchmark.

**Intervals.** Paired bootstrap over items, 10,000 resamples, seed 0. Resample the Spanish and English versions of an item together, and resample within each benchmark.

**Labels for table 37** (margin: 1 word break per 100 words). Apply the first that holds:
1. "No" if the 90% interval lies strictly between −1 and +1.
2. "Yes" if the 95% interval lies entirely above zero (more breakage in Spanish).
3. "Reverse" if the 95% interval lies entirely below zero.
4. "Inconclusive" otherwise.

**Power recompute.** Before any grid, recompute power with the pilot's real variance.
- Compute the smallest detectable effect of the table 37 contrast at the full main-analysis n, using spec-final §2.8's formula and the pilot's bootstrap standard error.
- Print it next to the margin of 1, with m = 5 and the "No reach" (`scripts/table37.py power`, on the word-break metric by default, with the same IFEval response-language exclusion). The humans read it; continue the run.

# Checkpoint 0

**Order of the GPU jobs, and what is dropped first.** Run the GPU jobs in this order: (1) load and parity, (2) memory check, (3) latency smoke (literature range first), (4) the pilot (the three `cp0-pilot-*` specs), and only then (5) the diagnostics: the cache-off runs of check (d), the `drop` sensitivity runs and the batch-effect check of step 4. If the cap gets tight, drop whole diagnostics (both languages together) in this order: first the cache-off runs, then the `drop` sensitivity runs, last the batch-effect check (the most informative of the three); never skip or shorten the pilot, which feeds the power recompute and the annotation sheets.

**Never cut the pilot pairs.** Run every pilot spec on all its items (50 pairs per benchmark). Never pass `--limit` to `bench.py run` on these specs: on batched cells it keeps the longest prompts, mostly Spanish, and breaks the es/en pairs. `--limit 48 --require-full-batches` is used only on the speed scripts (smoke and cache-off diagnostic), as written below.

**Timing repeats.** Pass `--warmup 1 --repeats 1` to every `speed_dllm.py` and `speed_ar.py` timing run of the smoke and of the diagnostics (not to `--memory-check`). The smoke is descriptive; more repeats would cost GPU time without changing a decision.

**Rules that resolve conflicts in checkpoint 0:**
- **The pilot is exempt from the cap check.** If the cap gets tight, drop the diagnostics first; then run the pilot even if its projection passes the cap, and record the overrun in COST.md.
- **Out of memory in the pilot.** If a pilot cell runs out of memory at batch 16 although the memory check passed, switch to batch 8 for the whole pilot and every later run (change `batch` in the three `cp0-pilot-*` specs; `cp0-batch1-mgsm.yaml` stays at batch 1; the cache-off runs of check (d) keep the batch of the cached check (d) they are compared with), record it as a deviation, and continue. `tests/unit/test_cp0_specs.py` pins batch 16 and then fails by design: do not edit the test, record the failure as expected.
- **Commits and resumes.** Do not commit before `DONE`. After `DONE`, commit only code changes you made (none is expected), never results, then stop. If you must relaunch and `bench.py run` refuses to resume because the git SHA changed, rerun it with `--allow-provenance-change` and record that as a deviation.
- **Failed GPU tests.** The Fast-dLLM v2 7B parity test failing is a harness failure (below). A failing LLaDA parity test or Qwen `test_ar_generate_gpu.py` does not stop checkpoint 0 (those models run in later checkpoints): report it under "Failures" and continue.
- **Harness failure.** If checks (a), (b) or (c) or the Fast-dLLM v2 7B parity test fail, write RESULT.md (with the failure, classified) and COST.md, and stop without writing `DONE`.
- **Other instructions in the repo.** For this run, this prompt also overrides `AGENTS.md`, `CLAUDE.md`, the project skills and code docstrings (for example "agents must never run it" in the GPU tests: you are approved to run the four GPU tests, exactly as written here) where they differ (no `git pull`, no research note before code, no vault log or session wrap-up: your output folder is the record).
- **Where to write things down.** Every choice on an ambiguous rule, every added dependency, every skipped test with its reason and the batch of every cell go into RESULT.md, section "Deviations and choices".

**1. Load and memory**
- Load the three models on the L4 in bf16 (`scripts/check_env.py --forward <key>`, through `job.sh --gpu`; download a missing snapshot first with `scripts/download_models.py <key>`, also through `job.sh --gpu`) and run their GPU parity tests, one `job.sh --gpu` job each, one after the other:
  - `env DLLM_PARITY_MODEL=fast-dllm-v2-7b uv run pytest -m gpu tests/gpu/test_parity_gpu.py -rA` (Fast-dLLM v2 7B against the official generate; `job.sh` accepts this one env prefix and no other);
  - `uv run pytest -m gpu tests/gpu/test_parity_llada_gpu.py -rA` (LLaDA-8B);
  - `uv run pytest -m gpu tests/gpu/test_batch_v2_gpu.py -rA` (batched decoder, check a on GPU);
  - `uv run pytest -m gpu tests/gpu/test_ar_generate_gpu.py -rA` (Qwen2.5-7B: `generate_batch` against `generate_greedy`; Qwen has no loop-parity case, so no test covers Qwen loop parity, and the Llama case in this file skips because Llama is not downloaded).
  - A skipped test is not a pass: report every skip with its reason (a skip usually means the snapshot is not in the local HF cache).
- Memory check, Fast-dLLM v2 (sub-block cache on) and Qwen: one batch of the 16 longest IFEval prompts across Spanish and English (`--dataset datasets/ifeval-v1.jsonl`, no `--lang`), with the stop suppressed so outputs reach the 1280 cap: `uv run python scripts/speed_dllm.py --model fast-dllm-v2-7b --spec configs/experiments/cp0-pilot-ifeval.yaml --memory-check --dataset datasets/ifeval-v1.jsonl` and `uv run python scripts/speed_ar.py --model qwen2.5-7b-instruct-ar --pairs-with fast-dllm-v2-7b --spec configs/experiments/cp0-pilot-ifeval.yaml --memory-check --dataset datasets/ifeval-v1.jsonl` (both through `job.sh --gpu`; the AR batch is 16 by default with `--memory-check`).
- If both fit, the global batch is 16; otherwise it is 8. Record peak allocated and reserved memory. `scripts/smoke_ratio.py memory` writes the choice and both peaks: `uv run python scripts/smoke_ratio.py memory --dllm <dLLM memory file(s)> --ar <AR memory file(s)> --out-csv results/comparison-final/checkpoint-0/tables/memory.csv --out-md results/comparison-final/checkpoint-0/tables/memory.md` (the files are the `...-memory.json` paths the speed scripts print, under `runs/speed/`).
- If batch 16 does not fit, rerun both memory checks with `--batch 8` and pass all four files to `scripts/smoke_ratio.py memory` (`--dllm` and `--ar` each take the batch-16 and the batch-8 file): the code returns no global batch until a batch-8 pair is measured.

**2. Validate the batched Fast-dLLM v2 decoder** on cases with a known answer before you trust it:
- (a) with the official rule (threshold), it reproduces the official `batch_sample` token for token (CPU: `tests/oracle/test_batch_loop_vs_official.py`; GPU: the `tests/gpu/test_batch_v2_gpu.py` job of step 1, which also checks the planner path against the vectorized threshold path; do not rerun it);
- (b) at batch 1 with the sub-block cache off, it reproduces the harness loop for top-k (CPU: `tests/integration/test_batch_trace_identity.py`);
- (c) at one token per step, every arm equals `co-reveal` (CPU: `tests/integration/test_arms_check_c.py`);
- (d) report token agreement between the global batch and batch 1. Take it from the smoke's τ = 0.9 runs on the same MGSM items, without extra generations: `uv run python scripts/batch_agreement.py --reference <batch-1 speed file> --other <global-batch speed file> --intersect --json results/comparison-final/checkpoint-0/tables/check-d-<lang>.json`, which compares the items both sides hold (the 48 shared items; excluded ids are listed). Report the share of identical items and, for each differing item, the first differing token: its index, block and sub-block. Evaluate (d) at the end of step 3, before the pilot. As a diagnostic, after the pilot (see the order above), also run the cache-off diagnostic, to separate the shared cache refresh from bf16 batch numerics, through `job.sh --gpu`, per language (`--lang es`, then `--lang en`): `uv run python scripts/speed_dllm.py --model fast-dllm-v2-7b --spec configs/experiments/cp0-pilot-mgsm.yaml --lang <es|en> --batch 1 --tau 0.9 --no-block-cache --warmup 1 --repeats 1`, and `uv run python scripts/speed_dllm.py --model fast-dllm-v2-7b --spec configs/experiments/cp0-pilot-mgsm.yaml --lang <es|en> --limit 48 --batch <global batch> --require-full-batches --tau 0.9 --no-block-cache --warmup 1 --repeats 1`. Then `uv run python scripts/batch_agreement.py --reference <no-cache B=1 file> --other <no-cache global-batch file> --intersect --json results/comparison-final/checkpoint-0/tables/check-d-nocache-<lang>.json`. Report its agreement next to the cached one, never in table 40. The flag is a diagnostic: its files are refused by the smoke table and by `--memory-check`.

A mismatch you cannot explain in checks (a), (b) or (c) is a harness failure: stop. Check (d) is reported with a diagnosis and never stops the run: in table 43 its result is the measured agreement, not pass or fail. Expect it to be low: on 2026-11-09 Fast-dLLM v2 agreed with batch 1 on 2 of 16 items at batch 8 and 16, (same note as above); a low agreement is the expected finding, not a harness failure. Check (d) covers Fast-dLLM v2 only.

**3. Latency smoke**
- First pick the literature case of Fast-dLLM v2 against its AR base: paper, table, GPU, batch and decoding rule. Write its dLLM/AR time ratio range to a file before you time anything: `uv run python scripts/smoke_ratio.py literature --out results/comparison-final/checkpoint-0/tables/literature-range.json --source <paper, e.g. arXiv id> --figure <figure or table> --gpu <GPU> --batch <batch of the case> --rule "<decoding rule as stated, or not stated>" --ar-model <the AR base> --quantity speedup|time-ratio --lo <lo> --hi <hi> --notes "<how you read the numbers>"` writes it and refuses to overwrite it. Enter the paper's numbers as printed: `--quantity speedup` if the paper reports a speedup (dLLM over AR), `time-ratio` only if it reports t_dLLM / t_AR; a wrong choice flips `in_range` and the file cannot be overwritten, so check it before you run the command. For a single reported value, set lo = hi and say so in `--notes`. The range is descriptive: it is reported next to the measured value, with every mismatch, and it never ends checkpoint 0.
- Then time Fast-dLLM v2 with τ = 0.9 and the sub-block cache on, against Qwen2.5-7B-Instruct at the same batch, on the same prompts and caps.
  - Use the MGSM pilot items in Spanish and in English.
  - Batch 1: all 50 items per language: `uv run python scripts/speed_dllm.py --model fast-dllm-v2-7b --spec configs/experiments/cp0-pilot-mgsm.yaml --lang <es|en> --batch 1 --tau 0.9 --warmup 1 --repeats 1` and `uv run python scripts/speed_ar.py --model qwen2.5-7b-instruct-ar --pairs-with fast-dllm-v2-7b --spec configs/experiments/cp0-pilot-mgsm.yaml --lang <es|en> --batch 1 --warmup 1 --repeats 1`.
  - Batch 8 and batch 16 (16 only if it fits): 48 of those items, so that every batch is full (6 × 8, 3 × 16): `uv run python scripts/speed_dllm.py --model fast-dllm-v2-7b --spec configs/experiments/cp0-pilot-mgsm.yaml --lang <es|en> --limit 48 --require-full-batches --batch <8|16> --tau 0.9 --warmup 1 --repeats 1` and `uv run python scripts/speed_ar.py --model qwen2.5-7b-instruct-ar --pairs-with fast-dllm-v2-7b --spec configs/experiments/cp0-pilot-mgsm.yaml --lang <es|en> --limit 48 --require-full-batches --batch <8|16> --warmup 1 --repeats 1`. All through `job.sh --gpu`, one at a time; `--finished-rows keep` is the default.
  - Drop sensitivity run (a diagnostic, after the pilot; see the order above), at the global batch only, per language: the same dLLM command with `--finished-rows drop` (`--limit 48 --require-full-batches --batch <global batch> --tau 0.9 --warmup 1 --repeats 1`). Then its keep-vs-drop agreement: `uv run python scripts/batch_agreement.py --keep-vs-drop --reference <keep file at the global batch> --other <drop file at the same batch> --json results/comparison-final/checkpoint-0/tables/keep-vs-drop-<lang>.json`.
- Use the wall time to finish the same items, with model load and warmup outside the timer. Report wall time, output words per second, tokens per second, tokens per forward (tokens over decode + commit forwards) and forwards per output word ((decode + commit) forwards over output words), with the decode-only forwards per word beside it and the prefill reported apart. The primary row is `--finished-rows keep`; the `drop` sensitivity row goes into table 40 with its keep-vs-drop agreement.
- The English ratio is compared with the literature range at the batch closest to the literature case's batch (table 40's `in_range` flag). The comparison is descriptive: an out-of-range ratio is reported with your diagnosis and every mismatch (GPU, batch, decoding rule, output length), and checkpoint 0 continues.
- The Spanish ratio and the Spanish vs English comparison are descriptive.

**4. Pilot**
- Fast-dLLM v2 at k = 1, k = 4 and τ = 0.9, Spanish and English, on the 50 pilot items of every benchmark, at the global batch.
- Then the power recompute ("Power recompute" above). The pre-built specs are `configs/experiments/cp0-pilot-mgsm.yaml`, `cp0-pilot-flores.yaml` and `cp0-pilot-ifeval.yaml` (batch 16; to fall back to 8 after a failed memory check, change `batch` in all three and nothing else, as their comments say). Run each with `bench.py run` through `job.sh --gpu` (one at a time), then `bench.py score --metric broken_words@2 --taus 1.5,2.0`, then `bench.py rows`, which writes `results/cp0-pilot-*/items.csv`. Then `uv run python scripts/table37.py power --items results/cp0-pilot-mgsm/items.csv results/cp0-pilot-flores/items.csv results/cp0-pilot-ifeval/items.csv --out-dir results/comparison-final/checkpoint-0/tables`.
- Batch-effect check (a diagnostic, run after the pilot; proposed 2026-11-09, see the spec's comment): `configs/experiments/cp0-batch1-mgsm.yaml` runs the MGSM pilot at k = 1 and k = 4 at batch 1. Run it with `bench.py run` through `job.sh --gpu`, then `bench.py score --metric broken_words@2 --taus 1.5,2.0`. Then `bench.py aggregate configs/experiments/cp0-batch1-mgsm.yaml --metric broken_words@2` (and the same for `cp0-pilot-mgsm.yaml` if not done), which writes `summary_broken_words_v2.csv` per language. Report in RESULT.md broken words per 100 words per language and k (the `broken_words@2` aggregate: all subtypes, descriptive), and the MGSM score per k (per language, mean `quality_primary` of `items.csv` from `uv run python scripts/table37.py scores --items results/cp0-batch1-mgsm/items.csv results/cp0-pilot-mgsm/items.csv --out-dir results/comparison-final/checkpoint-0/tables`, which writes `scores.csv`; `summary.csv` holds no task score; run `bench.py rows` on `cp0-batch1-mgsm.yaml` first), at batch 1 next to the same cells at the global batch, and the token agreement of each pair of run directories (`uv run python scripts/batch_agreement.py --reference <batch-1 run dir> --other <global-batch run dir> --json results/comparison-final/checkpoint-0/tables/batch-effect-k<1|4>.json`, with the run directories `runs/cp0-batch1-mgsm-fast-dllm-v2-7b-k<k>-b1-s0` and `runs/cp0-pilot-mgsm-fast-dllm-v2-7b-k<k>-b<global batch>-s0`; each holds both languages, and the agreement is reported over both). Descriptive: no label, and it never stops the run.

**5. CPU work** (after step 1, which downloads the tokenizers; table 35 can run before the pilot)
- Table 35 from the FLORES+ references: `uv run python scripts/fertility.py --out-dir results/comparison-final/checkpoint-0/tables` (all 1012 sentences per language; tokens per word over all tokens, the primary rate, and over the word-assigned tokens beside it; percentile bootstrap over sentences, 2,000 resamples, seed 0).
- One blinded annotation sheet per language for table 36 (`uv run python scripts/annotation_sheet.py --specs configs/experiments/cp0-pilot-mgsm.yaml configs/experiments/cp0-pilot-flores.yaml configs/experiments/cp0-pilot-ifeval.yaml --lang es --out-dir results/comparison-final/checkpoint-0/annotation`, and the same with `--lang en`), drawn from the pilot outputs after their `broken_words@2` scores, at tau 1.5 and seed 0, round-robin over the cells (experiment x setting):
  - 100 words the metric flags (single-token duplicates count as flagged);
  - 50 unflagged words of at least 2 tokens;
  - a second-labeller file (`annotation-<lang>-second.csv`, separate and blind) with 50 of the flagged and the 50 unflagged words. The key (`annotation-<lang>-key.csv`) un-blinds the sheet: never share it with labellers, never commit it.
- If a language has fewer than 100 flagged words, the script includes all of them and writes how many are missing in `annotation-<lang>-SHORTFALL.txt` (it writes that file even when nothing is missing; do not write your own).
- R3 noise check: `uv run python scripts/word_rule_agreement.py --runs <the run directories of the three pilot specs> --json results/comparison-final/checkpoint-0/tables/word_rule_agreement.json` (CPU, tokenizer only). Report its agreement per model and language in RESULT.md.

# Checkpoints 1–4

**Checkpoint 1**
- **First, before any GPU job: rescore the checkpoint 0 pilot with the current detector (CPU only).** The detector changed after checkpoint 0 (stamp `letters+nlcut+det2`), so the pilot's `broken_words@2` rows are stale and readers refuse them. For each of `cp0-pilot-mgsm.yaml`, `cp0-pilot-flores.yaml`, `cp0-pilot-ifeval.yaml` and `cp0-batch1-mgsm.yaml`: `bench.py score --metric broken_words@2 --taus 1.5,2.0`, `bench.py aggregate --metric broken_words@2`, then `bench.py rows`. Then rerun the power recompute on the three pilot item files with the decision metric: `uv run python scripts/table37.py power --items results/cp0-pilot-mgsm/items.csv results/cp0-pilot-flores/items.csv results/cp0-pilot-ifeval/items.csv --out-dir results/comparison-final/checkpoint-1/tables` (default metric `word_break`), and the pilot task scores with `scripts/table37.py scores` on the same files (output in the same folder). Report the new SDE next to the margin of 1, the pilot estimate, and the checkpoint 0 values (13.21 and 6.57 with the old all-subtype metric) in RESULT.md, section "Tables". These do not stop the run.
- k sweep: Fast-dLLM v2, top-k × `co-reveal`, k = 1, 2, 4 and 8, Spanish and English, on all main items of MGSM, FLORES+ and IFEval.
- The τ = 0.9 cell: Fast-dLLM v2, threshold × `co-reveal`, on the same items and languages.
- The LLaDA control.
- If an annotation sheet has fewer than 100 flagged words, complete it from this checkpoint's k = 8 outputs (same format) with `annotation_sheet.py --top-up`, which keeps existing row ids.
- Deliver 37 (`scripts/table37.py table`, with `--validation` from table 36 once human labels exist). Plots 30, 31 and 34 and tables 41 and 42 are tier B (see Plots and tables).

**Checkpoint 2:** the grouping arms (E3b) at k = 2 (Ciro, 2026-11-12; ADR-0014 leaves k open). Checkpoint 1's table 37 stays the only label; everything here is descriptive.
- **Arms**, defined in spec-final §6.0 and ADR-0014 (`vault/40-decisions/ADR-0014-e3b-arms-and-pard.md`; its implementation details were approved by Ciro on 2026-11-12): `co-reveal` (reuse checkpoint 1's k = 2 cell of `cp1-main-mgsm` and `cp1-main-ifeval`; do not run it again), `one-per-word`, `random-paced`, `no-adjacent-pair` and the `shifted-boundary` placebo. All are top-k with k = 2 on Fast-dLLM v2 (spec key `grouping:`, see `src/dllm_planners/bench/spec.py`).
- **Benchmarks:** MGSM and IFEval, Spanish and English, all main items (200 and 491 pairs), global batch 16. No FLORES+.
- **Same flow as checkpoint 1, so that the batches match.** Write one spec per benchmark, `configs/experiments/cp2-arms-mgsm.yaml` and `cp2-arms-ifeval.yaml`, copied from `cp1-main-mgsm.yaml` and `cp1-main-ifeval.yaml`: the same `-main` dataset file (Spanish and English in one file), `max_new_tokens`, `seeds: [0]`, `engine: batched` and `batch: [16]`. Canonical batches then hold the same items as in checkpoint 1. Do not split the languages into separate files or specs: that changes the batches, and the batch changes the tokens (checkpoint 0, batch-effect check). Never pass `--limit`.
- **Order**, so that a hard stop loses the least important cells: in each spec, `one-per-word`, then `random-paced`, then `no-adjacent-pair` and `shifted-boundary`. Run the MGSM spec before the IFEval spec. Check both specs with `bench.py plan` before the first GPU job.
- When fewer than 2 positions are eligible, reveal fewer and report the shortfall (`items.csv`: `requested_total`, `shortfall_steps`, `shortfall_positions`).
- Use the documented rule that assigns a masked position to a word (R3, `tokenization/predicted_words.py`).
- **After each spec** (CPU): `bench.py score --metric broken_words@2 --taus 1.5,2.0`, `bench.py aggregate --metric broken_words@2`, `bench.py rows`; at the end, `uv run python scripts/table37.py scores --items results/cp2-arms-mgsm/items.csv results/cp2-arms-ifeval/items.csv --out-dir results/comparison-final/checkpoint-2/tables`.
- **Outcome**, per cell and language, descriptive: word breaks per 100 words (non_word + splice, detector det2, Zipf τ 1.5; 2.0 as sensitivity), the same metric as table 37; repetition (duplicates per 100 words) beside it; scores with intervals; realized tokens per forward from `summary.csv`. Word breaks are hand arithmetic from the `summary_broken_words_v2.csv` counts, as in checkpoint 1 (Deviations, item 9): say that they include the IFEval response-language items.
- Paired arm − `co-reveal` contrasts with intervals (plot 32), table 38 and the updates of 34 and 41 have no script (`table37.py` leaves arm cells out on purpose). Report them absent with the reason "no script for the arm contrasts (tier B); the humans render them after the checkpoint". Do not write one.

**Checkpoint 3**, in this order (Ciro, 2026-11-14). Everything here is descriptive; checkpoint 1's table 37 stays the only label.
1. **Frontier:** `one-per-word` and `random-paced` (top-k × grouping, as in checkpoint 2) at k = 4 and k = 8, Fast-dLLM v2, MGSM and IFEval, Spanish and English, all main items, batch 16. Their k = 2 points come from checkpoint 2, and the `co-reveal` points at k = 1, 2, 4 and 8 from checkpoint 1: do not run any of them again.
2. **PARD:** count rule `threshold-prefix` × `co-reveal` (rate kind `threshold-prefix`, see `src/dllm_planners/bench/spec.py`) at its official configuration for Fast-dLLM v2 (2607.24306 §5; τ = 0.9 is expected: write down the value you used and where you read it), MGSM and IFEval, Spanish and English, all main items, batch 16. Its reference is checkpoint 1's threshold τ = 0.9 cell (`tau0.9-b16` of `cp1-main-mgsm` and `cp1-main-ifeval`): do not run it again.
3. **AR anchor:** Qwen2.5-7B-Instruct (`qwen2.5-7b-instruct-ar`, `pairs_with: fast-dllm-v2-7b`, rate `{kind: autoregressive, engine: hf-generate, batch: [16]}`) on MGSM, FLORES+ and IFEval, Spanish and English, all main items.

- **Same flow as checkpoints 1 and 2.** One spec per benchmark and model family, copied from `cp1-main-{mgsm,flores,ifeval}.yaml`: the same `-main` dataset file (Spanish and English in one file), `max_new_tokens` and `seeds: [0]`; batch 16. Fast-dLLM v2: `configs/experiments/cp3-dllm-mgsm.yaml` and `cp3-dllm-ifeval.yaml`, with `engine: batched`. Qwen: `cp3-ar-mgsm.yaml`, `cp3-ar-flores.yaml` and `cp3-ar-ifeval.yaml`. Do not split the languages into separate files or specs. Never pass `--limit`. Check every spec with `bench.py plan` before the first GPU job.
- **Order**, so that a hard stop loses the least important cells. Jobs: `cp3-dllm-mgsm`, `cp3-dllm-ifeval`, then `cp3-ar-mgsm`, `cp3-ar-ifeval`, `cp3-ar-flores`. Cells inside each Fast-dLLM v2 spec: `one-per-word` k = 4, `random-paced` k = 4, `one-per-word` k = 8, `random-paced` k = 8, then PARD.
- When fewer than k positions are eligible, reveal fewer and report the shortfall (`items.csv`: `requested_total`, `shortfall_steps`, `shortfall_positions`).
- **After each spec** (CPU): `bench.py score --metric broken_words@2 --taus 1.5,2.0`, `bench.py aggregate --metric broken_words@2`, `bench.py rows`. This includes the Qwen specs: Qwen's word breaks are scored like every other cell. At the end: `uv run python scripts/table37.py scores --items <the five cp3 items.csv> --out-dir results/comparison-final/checkpoint-3/tables`.
- **Outcome**, per cell and language, descriptive, as in checkpoint 2: word breaks per 100 words (non_word + splice, det2, Zipf τ 1.5; 2.0 as sensitivity) by hand arithmetic from `summary_broken_words_v2.csv` (say that they include the IFEval response-language items); repetition beside it; scores with intervals; realized tokens per forward from `summary.csv`. For Qwen: scores and word breaks per benchmark and language (table 39).
- Plot 33, table 39 and paired contrasts with intervals (arm or PARD minus its reference) have no script: report them absent with the reason "no script (tier B); the humans render them after the checkpoint". Do not write one.

Deliver the outcome above, 33 and 39 (both tier B, see Plots and tables), and the final version of every table that has a renderer.

**Checkpoint 4**, issue #27: planner vs model on the same weights (Ciro, 2026-11-18). The design is preregistered in `specs/comparison_experiment/checkpoint-4/preregistration.md`: read §2, §7 and §10 before any job. Everything you deliver here is descriptive and you assign no labels. The humans run `scripts/checkpoint4.py` on your outputs afterwards; do not run it.

Cells, all Fast-dLLM v2, Spanish and English, all main items, batch 16:
1. **L2R:** count rule `threshold-prefix` × `co-reveal` at τ = 1.0 (rate kind `threshold-prefix`, `tau: [1.0]`), on MGSM, FLORES+ and IFEval.
2. **PARD on FLORES+:** `threshold-prefix` × `co-reveal` at τ = 0.9, the value checkpoint 3 used.
3. **PARD replicate on MGSM:** τ = 0.9 again, on the MGSM main items. Its reference is checkpoint 3's `ptau0.9-b16` cell of `cp3-dllm-mgsm`: do not change any setting.
4. **PARD on IFEval, conditional.** After the MGSM job, compare the replicate's tokens with checkpoint 3's PARD:
   - Run `uv run python scripts/batch_agreement.py --replicate --reference <checkpoint 3 PARD MGSM run dir> --other <checkpoint 4 PARD MGSM run dir> --json results/comparison-final/checkpoint-4/tables/replicate-mgsm.json`.
   - If every item matches (n_identical equals n_items), the IFEval spec holds L2R only. Otherwise, add the PARD τ = 0.9 cell to the IFEval spec before its job starts.
   - If checkpoint 3's run directories are not on this VM, write the comparison as absent with that reason and take the rerun branch.
   - Write the branch you took, with its numbers, in RESULT.md.

**L2R check.** After the MGSM job and before the next one, read the `steps.jsonl` of the first finished L2R sample in each language. Every decode step must have exactly one chosen position, the smallest of `cand`, with `why` = `forced_leftmost`. If not, stop: it is a model/harness failure, and no further L2R cell runs.

**Same flow as checkpoints 1–3.**
- One spec per benchmark, copied from `cp1-main-{mgsm,flores,ifeval}.yaml`: the same `-main` dataset file (Spanish and English in one file), `max_new_tokens`, `seeds: [0]`, `engine: batched` and `batch: [16]`. The specs are `configs/experiments/cp4-dllm-mgsm.yaml` (L2R, then the PARD replicate), `cp4-dllm-flores.yaml` (L2R, then PARD) and `cp4-dllm-ifeval.yaml` (L2R, then the conditional PARD).
- Do not split the languages into separate files or specs. Never pass `--limit`. Check every spec with `bench.py plan` before the first GPU job.

**Order.** Jobs `cp4-dllm-mgsm`, `cp4-dllm-flores`, then `cp4-dllm-ifeval`. If the cap would cut a job, drop whole cells from the end of this order. Do not cut items in this checkpoint.

**After each spec** (CPU):
- `bench.py score --metric broken_words@2 --taus 1.5,2.0`, `bench.py aggregate --metric broken_words@2`, `bench.py rows`.
- `bench.py score --metric language_fidelity@1` and `bench.py aggregate --metric language_fidelity@1`, after fetching the model once with `scripts/fetch_lid.py`. If fidelity fails, report it absent with the error.
- At the end: `uv run python scripts/table37.py scores --items <the three cp4 items.csv> --out-dir results/comparison-final/checkpoint-4/tables`.

**Outcome**, per cell and language, descriptive, as in checkpoint 3:
- scores with intervals;
- word breaks per 100 words (non_word + splice, det2, Zipf τ 1.5; 2.0 as sensitivity), by hand arithmetic from `summary_broken_words_v2.csv`, saying that they include the IFEval response-language items;
- repetition beside it;
- realized tokens per forward from `summary.csv`;
- the replicate comparison;
- language fidelity where it ran.

The contrasts, labels, readings, decomposition, dose, sensitivity and output-length tables and the mechanism analysis are the humans' (`scripts/checkpoint4.py`, preregistration §3–§8). Report them absent with the reason "humans' analysis, preregistration §5".

**What RESULT.md must not say.** Do not write which direction the result supports. Do not call any number "the planner part" or "the model part", and do not call L2R a ceiling.

**Run directories.** List in RESULT.md the run directory of every checkpoint 4 cell, per benchmark and language. Leave everything under `runs/` in place.

**RESULT.md headline for checkpoint 4:** the replicate's token identity against checkpoint 3 (n_identical / n_items, per language), and the IFEval branch taken.

# Plots and tables

Use the spec-final `shells.md` layouts where one is named. Spanish and English always appear side by side.

**Tier B, deferred.** Plots 30 to 34 and tables 38, 39, 41 and 42 have no renderer on main yet (matplotlib is not a dependency). The humans add the renderers between checkpoints; you do not build them. `results/comparison-final/checkpoint-1/plots/make_plots.py` is the humans' renderer, run on a laptop after a checkpoint: do not run it. Until a renderer is on main, report each one absent in RESULT.md with the reason "renderer not built yet (tier B)", only in the checkpoint that would deliver it. Checkpoint 0 delivers none of them: its "Plots" section reads "none (tier B)" and it lists no later-checkpoint item as absent, and it writes no tier-B CSVs.

Plots (tier B, not built on main):
- 30. Broken words per 100 words vs k, Spanish vs English, Fast-dLLM v2, with LLaDA at k = 1 and 4 (F3a.2).
- 31. Score relative to k = 1 vs k, Spanish vs English; descriptive (F3a.1 layout, intervals only).
- 32. Forest plot at k = 2: each arm minus `co-reveal`, in word breaks and in score, with 95% intervals (F3b.1 layout, intervals only).
- 33. Frontier: broken words and score vs forward passes per word.
  - One curve per arm. `co-reveal` has points at k = 1, 2, 4 and 8; `one-per-word` and `random-paced` at k = 2, 4 and 8.
  - `no-adjacent-pair` and `shifted-boundary` are single points at k = 2.
  - Threshold τ = 0.9 and PARD are single points at the cost they realized; LLaDA (k = 1 and 4) and Qwen2.5-7B (one token per forward) are added as their own points.
- 34. Mechanism: break rate by how many pieces of the word were revealed in the same step.

Tables (38, 39, 41 and 42 are tier B, not built):
- 35. Tokens per word and % multi-token words, by tokenizer (qwen2.5, llada) and language (T0.1 layout). `scripts/fertility.py`.
- 36. Validation of the broken-word metric against human labels, by language: precision (with its Wilson 95% interval) and Cohen's kappa. Sheet: `scripts/annotation_sheet.py`. The reader is `analysis/table36.py`, which has no script on main. In checkpoint 0 table 36 reads "absent: no human labels". Recall: "not estimated".
  - The humans supply the labels in `results/comparison-final/human_labels/`.
  - If none are there, the cell reads "absent: no human labels".
- 37. The decision at k = 4 on word breaks (non_word + splice per 100 words): Spanish minus English difference, interval, label and validation status. `scripts/table37.py table`, with the per-benchmark rows beside the pooled one.
- 38. Validity of each arm: realized tokens per forward pass, steps with a shortfall, and extra forward passes compared with `co-reveal` (T3b.1).
- 39. AR anchor: scores and word breaks per 100 words of Qwen2.5-7B-Instruct on the same benchmarks and languages.
- 40. Latency smoke, by language and batch (1, 8, 16):
  - the measured dLLM/AR time ratio and output words per second;
  - the literature range (English only), with the source and every mismatch (GPU, batch, decoding rule, output length). Built by `scripts/smoke_ratio.py literature` (before timing) and `table` (run once, after the diagnostics): `uv run python scripts/smoke_ratio.py table --literature results/comparison-final/checkpoint-0/tables/literature-range.json --dllm <the keep dLLM files> --ar <the AR files> [--drop <the drop files> --drop-agreement <the keep-vs-drop reports>] --out-csv results/comparison-final/checkpoint-0/tables/table40.csv --out-md results/comparison-final/checkpoint-0/tables/table40.md`; the `finished_rows: drop` sensitivity row is added where it exists. The table also prints each dLLM cell's prefill forward total and the batch's total forward passes (counted once per batch call).
- 41. Qualitative examples of broken words, drawn at random with a fixed seed (T3b.2).
- 42. The τ = 0.9 cell, Spanish vs English, descriptive: broken words per 100 words, score per benchmark, tokens per forward and forwards per output word.
- 43. Decoder validation: checks (a)–(c) with pass or fail, check (d) as its measured agreement (no pass or fail), the chosen global batch and peak memory. `scripts/smoke_ratio.py memory` gives the batch and the peaks; the pass or fail of each check is written by hand from its test output and the `batch_agreement.py` report.

# Output contract

Write everything to `results/comparison-final/checkpoint-<N>/`:
- `RESULT.md`. The first line is a one-line headline with the key number:
  - in checkpoint 0: the English time ratio t_dLLM / t_AR and the speedup, `keep`, at the batch closest to the literature case's batch, against the literature range; then "SDE (m = 1, τ 1.5): <value> vs margin 1";
  - in checkpoints 1–3: the table 37 difference, its interval, its label and its validation status;
  - in checkpoint 4: the headline its section defines.

  Then, in this order, with these section titles: "Tables" (every table filled so far, in markdown), "Plots" (the list, or "none" with the reason), "Deviations and choices", "Absent cells" (each with its reason), "Failures" (each classified as model/harness or spec), "Not reviewed by a human".
- `tables/`: CSV, Markdown or JSON files, each named below or by its script. `plots/*.png` once a renderer exists (tier B); every plot footer names L4, bf16, the batch, the decoding, the commit SHA and the source CSV.
- `COST.md`: measured L4-hours per `job.sh` job and for the checkpoint, plus the projection for every remaining checkpoint. Extrapolate a setting you did not measure from the nearest measured one and label it "extrapolated".
- `PROGRESS.md`: one line "HH:MM done / next" every 15 minutes, written by the ticker (`ticker.sh`), not by you. Set its "next" text with `job.sh note "<text>"`.
- `RUNLOG.md`: every job with its start, end and exit code, written by the job wrapper (`job.sh`), not by you.
- `DONE`, written last.

**Checkpoint 0 deliverables (checklist).** All under `results/comparison-final/checkpoint-0/`. Check every line before you write `DONE`; a line you cannot fill goes to "Absent cells" with its reason.

| Path | Contents | Written by |
|---|---|---|
| `RESULT.md` | headline (above); then: tables 35, 36 ("absent: no human labels"), 40 and 43 in markdown; the SDE at m = 1 and m = 5 and the "No reach"; check (d) cached and cache-off agreement per language, with a diagnosis; keep-vs-drop agreement; the batch-effect check (broken words per 100 words and MGSM score per language and k at batch 1 and at the global batch, with each pair's token agreement); the R3 agreement per model and language; every parity and GPU test with passed / failed / skipped counts and each skip's reason; then the sections listed above. No plots, and do not run `table37.py table` on the pilot. | you |
| `COST.md` | as above | you |
| `tables/memory.csv`, `tables/memory.md` | global batch and peak allocated and reserved memory | `smoke_ratio.py memory` |
| `tables/literature-range.json` | literature case and range, written before any timing | `smoke_ratio.py literature` |
| `tables/table40.csv`, `tables/table40.md` | latency smoke, by language and batch, with the `drop` row | `smoke_ratio.py table`, run once, after the diagnostics |
| `tables/check-d-es.json`, `tables/check-d-en.json` | check (d), sub-block cache on | `batch_agreement.py --intersect` |
| `tables/check-d-nocache-es.json`, `tables/check-d-nocache-en.json` | check (d), cache off | `batch_agreement.py --intersect` |
| `tables/keep-vs-drop-es.json`, `tables/keep-vs-drop-en.json` | keep-vs-drop token agreement | `batch_agreement.py --keep-vs-drop` |
| `tables/batch-effect-k1.json`, `tables/batch-effect-k4.json` | batch 1 vs global batch token agreement, MGSM pilot | `batch_agreement.py` |
| `tables/sde.csv` | power recompute | `table37.py power` |
| `tables/35.csv`, `tables/35.md`, `tables/35.json` | table 35 | `fertility.py` |
| `tables/word_rule_agreement.json` | R3 noise check | `word_rule_agreement.py` |
| `tables/table43.md` | checks (a)–(c) pass or fail with test counts, (d) as measured agreement, global batch, peak memory | you |
| `annotation/annotation-es.csv`, `annotation-en.csv`, `annotation-<lang>-second.csv`, `annotation-<lang>-key.csv`, `annotation-<lang>-SHORTFALL.txt` | blinded sheets, second-labeller files, keys (never commit or share them), shortfall | `annotation_sheet.py` |
| `DONE` | empty; written last | you |

Outside this folder, the bench writes `results/cp0-pilot-{mgsm,flores,ifeval}/` and `results/cp0-batch1-mgsm/` (`report.json`, `summary.csv`, `paired.csv`, `items.csv`), and the speed scripts write `runs/speed/*.json`. Leave them where they are and cite their paths in RESULT.md. `RUNLOG.md`, `PROGRESS.md`, `jobs/` and `launch-env.txt` are written by the launcher and wrappers, never by you.

Raw generations and per-step traces go under `runs/` (gitignored) and stay on the disk; the launcher collects your session trace.

Honest partial work is the norm. A cell that was not run, not validated, or cut by the cap is listed as absent with its reason. Every filled cell comes from its own measured runs.
