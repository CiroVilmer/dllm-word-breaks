# Launch readiness (checkpoint 0) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** make checkpoint 0 of `specs/comparison_experiment/worker/prompt-final.md` launchable on the L4 (tier A of the launch-readiness prompt).

**Architecture:** seven independent streams, each in its own worktree and branch, fast-forwarded to `main` after its task review. Streams never edit the same file, except where a task says so. `ARCHITECTURE.md`, `AGENTS.md` and `prompt-final.md` are touched only by Task 11.

**Tech Stack:** Python 3.11, uv, pytest, ruff, numpy, bash (Git Bash on Windows, bash on the VM).

**Spec:** `specs/comparison_experiment/worker/prompt-final.md` (binding), research note `vault/10-research/investigations/2026-11-08-launch-readiness.md` (findings, file:line pointers), Ciro's decisions of 2026-11-08 recorded in this plan.

## Global Constraints

- No new dependency (matplotlib is tier B). No GPU in any test; GPU tests stay under `tests/gpu/` and are not touched.
- Do not edit `ARCHITECTURE.md`, `AGENTS.md`, `README*.md`, `specs/comparison_experiment/worker/prompt-final.md` or any ADR (Task 11 owns the docs).
- Every new behaviour has a CPU test that pins the spec's values verbatim. `uv run pytest -q` and `uv run ruff check .` pass before each commit.
- Conventional Commits, English code and comments, no `Co-Authored-By` or AI trailers.
- Claims in docstrings: measured / sourced / hypothesis (AGENTS.md "Claims and evidence").
- Spec values: batch 16 (fallback 8); B=1 on 50 items per language, B=8 and B=16 on 48 items (6 x 8, 3 x 16); caps MGSM 512, FLORES+ 128, IFEval 1280; pilot 50 pairs per benchmark; main 200 / 962 / 491; bootstrap 10,000 resamples, seed 0; margin 1 broken word per 100 words; labels No (90% CI strictly inside (-1, +1)) -> Yes (95% CI > 0) -> Reverse (95% CI < 0) -> Inconclusive; Zipf tau 1.5 primary, 2.0 sensitivity; validated iff precision >= 0.80 and kappa >= 0.60.

## Ciro's decisions (2026-11-08)

1. Literature range: written before timing, reported next to the measured value with every mismatch; **descriptive, it never ends checkpoint 0**.
2. Forwards per word headline = (decode + commit) / words, decode-only printed beside it; `tokens_per_forward` uses the same (decode + commit) denominator.
3. Check (d): `--intersect` over the shared items (excluded ids listed); first difference = token index + block + sub-block (no change to the timed loop).
4. FLORES cut: strip leading whitespace, then cut at the first newline; the same cut applies to `broken_words@2` on FLORES items.
5. `decide()` default precedence No-first; pooled ratio over the union of items, stratified by benchmark, per-benchmark contrasts printed beside; SDE printed with m = 1, m = 5 and "No reach".
6. Table 35: all 1012 sentences; tokens/word over all tokens (primary) plus over word-assigned tokens; a token spanning two words goes to the word of its first letter; bootstrap CI over sentences, 2,000 resamples, seed 0; build new (do not merge `origin/fs/exp-fertility`).
7. Annotation: round-robin over cells (experiment x setting); precision = plain Wilson on the 100 flagged; single-token duplicates count as flagged; second labeller in a separate blind file; new script.
8. Memory check: 16 longest IFEval prompts across es + en; `--dataset` flag on the speed scripts (no throwaway spec).
9. Launcher: model `claude-opus-5-5`, effort `xhigh`, no fallback model; auth `ANTHROPIC_API_KEY`; worker may `git commit` locally, push denied, results leave by `gcloud compute scp` or `git bundle`; GPU commands only through `job.sh`, a named list of CPU scripts directly, no arbitrary `python -c`; FLORES+ missing aborts the launch; the launcher enforces `HUMAN_APPROVED`, the agent re-checks.

## Review Focus

1. A batch that mixes es and en in the smoke (must be impossible with `--lang`).
2. A B = 8/16 smoke run on 50 items (short last batch) must be refused with `--require-full-batches`.
3. Check (d) silently intersecting: the default stays strict; `--intersect` always lists excluded ids.
4. A FLORES output starting with `"\n"` must not become empty, in chrF++ and in broken words alike.
5. The worker writing `HUMAN_APPROVED` or launching a GPU command outside `job.sh` (no RUNLOG line).

## Streams and file ownership

| Stream | Tasks (serial within a stream) | Branch / worktree | Owns |
|---|---|---|---|
| A | 1 | `cv/feat-worker-launcher` / `../dllm-planners-wt-launcher` | `specs/comparison_experiment/worker/*` except `prompt-final.md`, `vault/55-runbooks/runbook-gcp-l4.md`, `tests/unit/test_worker_scripts.py` |
| C | 2 -> 3 -> 4 | `cv/feat-smoke` / `../dllm-planners-wt-smoke` | `src/dllm_planners/speed/*`, `scripts/speed_*.py`, `analysis/batch_agreement.py`, `scripts/batch_agreement.py`, `scripts/smoke_ratio.py`, `src/dllm_planners/analysis/smoke.py` |
| D1 | 5 -> 6 | `cv/feat-table37-stats` / `../dllm-planners-wt-stats37` | `analysis/contrasts.py`, `analysis/table37.py`, `scripts/table37.py`, `analysis/items.py` (new functions and the STATS map only) |
| D2 | 7 | `cv/fix-flores-cut` / `../dllm-planners-wt-florescut` | `scoring/flores.py`, `metrics/words.py`, `metrics/broken_words_v2.py`, the doc comment at `analysis/items.py:41-42` |
| E | 8 | `cv/feat-fertility` / `../dllm-planners-wt-fertility` | `tokenization/fertility.py`, `scripts/fertility.py` |
| F | 9 | `cv/feat-annotation-sheet` / `../dllm-planners-wt-annotation` | `scripts/annotation_sheet.py`, `analysis/annotation.py`, `analysis/table36.py`, `analysis/validation.py` (reuse, edit only if needed) |
| B | 10 | `cv/feat-cp0-specs` / `../dllm-planners-wt-cp0specs` | `configs/experiments/cp0-*.yaml`, `tests/unit/test_cp0_specs.py` |
| docs | 11 (after all) | `cv/docs-launch-readiness` | `ARCHITECTURE.md`, `AGENTS.md`, `prompt-final.md`, `tests/README.md` |

---

### Task 1: Worker launcher, job wrapper, ticker, runbook

**Files:**
- Create: `specs/comparison_experiment/worker/{run.sh,agent.json,settings.json,job.sh,_job_inner.sh,ticker.sh,append-system-prompt.md}`
- Modify: `vault/55-runbooks/runbook-gcp-l4.md` (content in Spanish)
- Test: `tests/unit/test_worker_scripts.py` (pytest drives bash; skip if `bash` is not on PATH)

**Interfaces:**
- Produces: `job.sh start <name> [--gpu] -- <cmd...>` (exit 0 after launching detached), `job.sh wait <name>|--any [--max SECS]` (exit 0 ended OK, 1 ended with failure, 10 still running), `job.sh status [<name>]` (one line per job: `name state elapsed exit`, state in RUNNING|DONE|FAILED|LOST), `job.sh note "<text>"`, `job.sh list`. State dir `results/comparison-final/checkpoint-$N/jobs/<name>/` with `cmd`, `start`, `pid`, `end`, `exit`, `log`. `N` is read from `.worker_state/checkpoint` (written by `run.sh`), never from the agent.
- RUNLOG line format (`results/comparison-final/checkpoint-$N/RUNLOG.md`): `- <ISO8601 UTC> START <name> :: <cmd>` and `- <ISO8601 UTC> END <name> exit=<code> elapsed=<s>s`.
- PROGRESS line (`PROGRESS.md`, every 900 s by `ticker.sh`): `HH:MM done: <jobs finished since last tick or -> / next: <last note or running jobs>`.

Requirements (design: research note section (a)):
- `job.sh start` validates `<name>` against `^[a-z0-9][a-z0-9._-]{0,63}$`, refuses a running or finished name (unless `--rerun`), and validates the command against a hard-coded allowlist: `uv run python scripts/(bench|speed_ar|speed_dllm|check_env|download_models|batch_agreement|word_rule_agreement)\.py( |$)` and `uv run pytest -m gpu`; rejects `;`, `&&`, `||`, `|`, backtick, `$(`, `>`, `<`, newline. Launch with `setsid nohup`; the inner script writes `exit` atomically (`exit.tmp` then `mv`) and the END line; a TERM/INT trap writes `exit=143`. `status` reports `LOST` for a dead pid with no `exit`.
- `wait --max` defaults to 840 s; polls every 20 s.
- `settings.json`: allow `Read`, `Edit`, `Write`, `Glob`, `Grep`, `WebFetch`, `WebSearch`, `Bash(bash specs/comparison_experiment/worker/job.sh *)`, `Bash(uv run pytest *)`, `Bash(uv run ruff *)`, `Bash(uv sync --locked)`, `Bash(nvidia-smi)`, `Bash(nvidia-smi *)`, read-only git (`status`, `diff`, `log`, `show`, `branch`), `Bash(git switch -c *)`, `Bash(git add *)`, `Bash(git commit *)`, `ls cat head tail wc grep df du free date sed -n sha256sum mkdir`, and direct CPU scripts only: `uv run python scripts/build_benchmarks.py *`, `scripts/fetch_dictionaries.py *`, `scripts/fetch_lid.py *`, `scripts/fetch_literature.py *`, `scripts/bench.py plan|status|score|aggregate|report|rows|export-annotation *`, `scripts/fertility.py *`, `scripts/annotation_sheet.py *`, `scripts/smoke_ratio.py *`, `scripts/table37.py *`, `scripts/batch_agreement.py *`, `scripts/word_rule_agreement.py *`. Deny: `git push` (all forms), `git remote`, `git config`, `git reset --hard`, `git checkout main`, `git switch main`, `git rebase`, `git merge`, `rm -rf`, `sudo`, `gcloud`, `curl`, `wget`, `Read(.env*)`, Edit/Write of `results/comparison-final/*/HUMAN_APPROVED`, `specs/comparison_experiment/worker/**`, `specs/comparison_experiment/spec-final/**`. No `python -c`.
- `run.sh`: refuses inside Claude Code (`CLAUDECODE`); requires `ANTHROPIC_API_KEY`; checks `nvidia-smi`, `uv`, free disk >= 100 GB, a lock file; picks the first `checkpoint-N` (0..3) without `DONE` (all done: print and exit 0); N > 0 needs `checkpoint-(N-1)/HUMAN_APPROVED` else prints one line and exits 0; aborts if `datasets/gated/flores-plus-devtest-v1*.jsonl` is missing or `.cache` Hunspell dictionaries are missing; writes `.worker_state/checkpoint`; records env (date, commit, dirty flag, claude version, model, effort, settings sha256, GPU) to `results/comparison-final/checkpoint-N/launch-env.txt`; starts `ticker.sh`; runs `claude -p --settings ... --setting-sources project --strict-mcp-config --agents agent.json --agent experiment-worker --model claude-opus-5-5 --effort xhigh --permission-mode dontAsk --session-id <uuid> --output-format stream-json --verbose --append-system-prompt "<append file + This launch runs checkpoint N; output folder results/comparison-final/checkpoint-N/>" "<prompt-final.md, CR stripped>"` with `BASH_MAX_TIMEOUT_MS=1200000`, stdout to `runs/worker/<ts>-ckpt-N/session.jsonl`; on exit kills the ticker, appends `LAUNCH END exit=<code>` to RUNLOG, copies the session trace into `runs/worker/<ts>-ckpt-N/trace/` and prints running jobs (never kills them). The `claude` binary is overridable by `WORKER_CLAUDE_BIN` (tests use a stub). Verify every flag against `claude --help` on this machine.
- `append-system-prompt.md`: one simple command per Bash call; every GPU command through `job.sh start`, poll with `job.sh wait`; on start run `job.sh list` and resume jobs from an earlier launch; RUNLOG/PROGRESS are written by the wrapper and ticker.
- Runbook (Spanish): VM `dllm-research-l4`, `set-scheduling --max-run-duration=<cap+10%> --instance-termination-action=STOP` before each start (the timer restarts at every start: track cumulative L4-hours by hand), `.env` with `HF_TOKEN` and `ANTHROPIC_API_KEY`, `build_benchmarks.py build flores-plus-devtest`, `fetch_dictionaries.py`, `download_models.py` for the three keys, `bash specs/comparison_experiment/worker/run.sh` inside tmux, collecting results (`gcloud compute scp`, `git bundle`), `--strict-host-key-checking=no` and the base64-over-ssh trick on Windows when `pscp` fails.

Tests (`tests/unit/test_worker_scripts.py`, each with a temp repo dir):
- `test_job_name_validation` (`Bad Name`, `-x`, 65 chars refused; `smoke.b16-es` accepted).
- `test_job_command_allowlist` (`uv run python scripts/bench.py run x.yaml` accepted; `uv run python -c 1`, `rm -rf x`, `uv run python scripts/bench.py run x.yaml; rm x`, `... | tee`, `$(...)` refused, nothing written).
- `test_job_start_wait_exit_codes` (stub command exiting 0 and 3: `wait` returns 0 and 1; `exit` files hold 0 and 3; RUNLOG has one START and one END each with `exit=0`/`exit=3`).
- `test_job_wait_timeout_returns_10`, `test_job_status_lost` (fake pid file with dead pid, no exit).
- `test_launcher_picks_first_checkpoint_without_done`, `test_launcher_gate_requires_human_approved` (checkpoint-0 DONE, no HUMAN_APPROVED: exits 0, one line, stub claude never called), `test_launcher_requires_api_key`, `test_launcher_aborts_without_flores`.
- `test_settings_json_policy`: parse `settings.json`; assert `git push` denied, no allow entry contains `python -c`, `job.sh` allowed, `bench.py run` not allowed directly.

- [ ] Steps: write failing tests -> implement -> `uv run pytest tests/unit/test_worker_scripts.py -q` -> full suite + ruff -> commit `feat(worker): launcher, job wrapper and ticker for the comparison worker` (+ `docs(vault): rewrite the L4 runbook for the worker launch`).

### Task 2: Speed scripts: per-language items, exact batches, dataset override, memory flags

**Files:** Modify `src/dllm_planners/speed/batching.py`, `speed/ar.py`, `speed/dllm.py`, `scripts/speed_ar.py`, `scripts/speed_dllm.py`. Test: `tests/unit/test_speed_items.py`, extend `tests/integration/test_speed_dllm_cpu.py` and the AR speed CPU tests.

**Interfaces (produces):**
- `select_speed_items(items: Sequence[DatasetItem], *, lang: str | None, limit: int | None, require_full_batch: int | None = None) -> tuple[DatasetItem, ...]` in `speed/batching.py`: filter `item.lang == lang` first, then `bench.spec.select_items(..., limit)`; `ValueError` for a `lang` with no item, and for `len(result) % require_full_batch != 0`.
- CLI on both scripts: `--lang {es,en}`, `--require-full-batches`, `--dataset PATH` (overrides the spec's dataset; recorded). `speed_ar.py --batch N` (mutually exclusive with `--max-batch`, runs exactly `[N]`).
- Output header fields on both sides (timing and memory files): `lang` (null when unset), `item_ids` (sorted), `dataset`, `started_at_utc`; `per_batch[*].prompt_lens` (one int per row, prompt token count). Memory files: `reached_cap` (bool, every row has `new_tokens == max_new_tokens`). `speed/dllm.py` `memory_check` asserts `adapter.block_cache`.
- dLLM metrics: `tokens_per_forward` = tokens / (decode + commit) forwards (was `/ row_active_fwd`); new `decode_forwards_per_word` = decode forwards / words beside `gen_forwards_per_word`.

Tests: `lang="es"` on a 50 es + 50 en synthetic file gives 50 `es` items, `limit=48` gives 48 nested in the 50, es and en 48-sets share `pair` ids; `canonical_batches` on 48 with B 8 -> 6 batches of 8, B 16 -> 3 of 16, no batch holds two languages; `require_full_batch=16` on 50 raises, on 48 passes; `lang=None, limit=48` on the mixed file still gives 24 + 24; `speed_ar --batch 8` calls the runner once with batch 8 (never 1, 2, 4); `--batch 8 --max-batch 16` is a usage error; CLI `--lang es --limit 48 --batch 16` on the stub writes `n_prompts == 48`, 3 x 16 batches, header `lang == "es"`; `--dataset` replaces the items (1082-item fixture not needed: a small file); memory file `reached_cap` true on the stub at the cap and false when one row stops early; `tokens_per_forward * gen_forwards_per_word == tokens / words` on a stub run.

- [ ] Steps: failing tests -> implement -> targeted tests -> full suite + ruff -> commit `feat(speed): per-language items, exact AR batch, dataset override and memory cap flag`.

### Task 3: Check (d): intersect and first-difference block

**Files:** Modify `src/dllm_planners/analysis/batch_agreement.py`, `scripts/batch_agreement.py`. Test: extend the existing batch-agreement tests.

**Interfaces:** Consumes Task 2's `per_batch[*].prompt_lens`. Produces `agreement(reference, other, *, intersect: bool = False, ...)`, `compare(..., intersect=False)`, CLI `--intersect`; the report gains `intersect`, `excluded_reference`, `excluded_other` (sorted ids), and per differing item `first_diff_token`, `first_diff_block`, `first_diff_sub_block` (absolute position `p = prompt_len + token_index`, block `p // 32`, sub-block `(p % 32) // 8`; null when the side has no `prompt_lens`).

Tests: reference 50 ids, other 48: strict raises naming the 2 ids; `intersect=True` -> `n_items` 48, `excluded_reference` the 2 ids, `excluded_other` empty, shares on 48; empty intersection raises; CLI `--intersect` prints the exclusion count; prompt_len 40, first diff at token 5 -> block 1, sub-block 1; identical rows -> nulls; `--keep-vs-drop` with equal 48-id sets unchanged.

- [ ] Steps: failing tests -> implement -> tests -> suite + ruff -> commit `feat(analysis): check d over the shared items with the first differing block`.

### Task 4: Smoke ratio, literature range and memory summary (tables 40 and 43)

**Files:** Create `src/dllm_planners/analysis/smoke.py`, `scripts/smoke_ratio.py`. Test: `tests/unit/test_smoke_ratio.py`.

**Interfaces:** Consumes Task 2's headers (`lang`, `item_ids`, `started_at_utc`, `reached_cap`, `scope`, `batch`, `max_new_tokens`, `finished_rows`). Produces:
- `write_literature_range(path, *, source, figure, gpu, batch, decoding_rule, ar_model, quantity, lo, hi, notes, now=None) -> dict`; CLI `smoke_ratio.py literature --out ... --source ... --figure ... --gpu ... --batch N --rule ... --quantity speedup --lo X --hi Y --notes ...`. Stores the speedup range (t_AR / t_dLLM) and the derived time-ratio range (1/hi, 1/lo), `written_at_utc`, git sha. Refuses an existing path, `lo > hi`, non-positive values. Numbers are inputs, never hard-coded.
- `smoke_table(literature, dllm_files, ar_files, drop_files=(), drop_agreement=None) -> list[dict]`; CLI `smoke_ratio.py table --literature F --dllm F... --ar F... [--drop F...] [--drop-agreement F] --out-csv --out-md`. One row per (lang, batch): n_items, dLLM and AR wall (mean over repeats of the summed batch walls), speedup and time ratio, words/s, tokens/s both sides, dLLM tokens/forward, gen_forwards_per_word, decode_forwards_per_word; English rows carry the literature range, source and a mismatch list (GPU, batch, decoding rule, output length); `in_range` only on the English row at the batch closest to the literature batch, and the row is labelled `descriptive` (Ciro decision 1: it never ends the checkpoint). Refuses: differing `lang`, `item_ids`, `max_new_tokens`, realized `batch`; an OOM file; a memory file; wrong `scope` per side; `fixed_length: true` on the AR side; `finished_rows != keep` in the main set; a literature file written after the earliest timing file's `started_at_utc`; a batch outside {1, 8, 16}; a B > 1 file whose item count is not a multiple of B. Missing cells are written as absent.
- `memory_summary(dllm_mem, ar_mem) -> dict`; CLI `smoke_ratio.py memory --dllm F --ar F --out-csv --out-md`: refuses differing `ids`; global batch 16 if both files fit at 16 with `reached_cap` true, else 8; peaks allocated and reserved per model for table 43.

Tests: fixtures for es and en at B 1 (50 items), 8 and 16 (48) -> 6 rows, n_items 50/48/48; mismatched ids, lang, cap or batch raise; literature newer than timing raises; `lo > hi` and an existing path raise; dLLM 10 s vs AR 25 s -> speedup 2.5, time ratio 0.4; English in-range flag at the boundary; Spanish rows never flagged; memory: both fit -> 16, one OOM -> 8, `reached_cap` false -> 8.

- [ ] Steps: failing tests -> implement -> tests -> suite + ruff -> commit `feat(analysis): smoke ratio, literature range and memory summary for tables 40 and 43`.

### Task 5: Contrasts core: seed 0, strata, No-first labels, SDE from an SE

**Files:** Modify `src/dllm_planners/analysis/contrasts.py`, `tests/unit/test_contrasts.py`.

**Interfaces (produces):**
- `BOOT_SEED = 0`; `N_RESAMPLES = 10_000` unchanged. `test_chrf_bootstrap_replicates_equal_sacrebleu_paired_bootstrap` passes `seed=12345` explicitly.
- `bootstrap_contrast(..., strata: Mapping[str, str] | None = None, draw_sizes: Mapping[str, int] | None = None)`: `strata=None` is byte-identical to today; with strata (paired only) every id needs a stratum, draws are per stratum (one generator per stratum, `np.random.default_rng([seed, 2, stratum_index])`), es and en share draws, `draw_sizes` overrides the per-stratum draw count; `ContrastResult.strata_sizes: dict[str, int]`.
- `decide(..., precedence: Literal["no-first", "effect-first"] = "no-first")` and `Decision.effect_below_delta: bool`; `decide_family` same default.
- `sde_from_se(se_full: float, *, n_tests: int = 1, alpha: float = 0.05, power: float = 0.80) -> DetectableEffect` (formula of spec-final §2.8: `(z_{1-alpha/(2m)} + z_power) x SE`, plus `no_reach = (z_0.95 + z_0.90) x SE`).

Tests: `BOOT_SEED == 0`, defaults reproducible, seed 0 differs from seed 1; strata keep sizes per resample and share es/en draws; one stratum = same estimate as unstratified; pooled ratio estimate equals Σ broken / Σ words x 100 and the hand DiD; stratified SE below unstratified on strata with different means (2,000 resamples); chunk invariance; errors (missing stratum, `paired=False`, empty stratum); labels on the six cases of the research note (90% inside (-1,+1) -> no; also significant -> no with `effect_below_delta`; boundary at exactly -1 -> not no; ci95 (0.2, 1.5) -> yes; ci95 (-1.5, -0.2) -> reverse; otherwise inconclusive); SDE: SE 0.30, m = 1 -> 0.84048, m = 5 -> 1.02523, no_reach -> 0.87792 (tolerance 1e-4). Update existing `decide` expectations that flip.

- [ ] Steps: failing tests -> implement -> tests -> suite + ruff -> commit `fix(analysis): bootstrap seed 0, per-benchmark strata, No-first labels and SDE from an SE`.

### Task 6: Table 37 driver, power recompute and per-tau rows

**Files:** Modify `src/dllm_planners/analysis/items.py` (new functions, STATS map); create `analysis/table37.py`, `scripts/table37.py`. Test: `tests/unit/test_table37.py`.

**Interfaces:** Consumes Task 5 (`strata`, `draw_sizes`, `decide(precedence="no-first")`, `sde_from_se`). Produces:
- `contrast_rows_pooled(rows, stats, *, strata_key="benchmark", cell_keys=("model","setting","lang"), item_key="pair", where=None) -> tuple[list[dict], dict[str, str], int]`; raises when a `pair` sits in two strata or `strata_key` is in `cell_keys`.
- STATS gains `nfe_decode_per_word` (`nfe_decode`, `out_words`).
- `validation_status(precision: float | None, kappa: float | None) -> Literal["unvalidated", "validated", "failed validation"]` (None in either -> unvalidated).
- `table37(rows, *, model, k_low, k_high, tau, n_resamples=10_000, seed=0, validation=None) -> list[dict]`: rows `pooled`, `mgsm`, `flores`, `ifeval` with `estimate, ci90_low, ci90_high, ci95_low, ci95_high, se, n_pairs, label, effect_below_delta, validation_es, validation_en, n_resamples, seed, margin`; only `pooled` carries a label.
- `power_recompute(pilot_rows, *, model, k_low, k_high, tau, draw_sizes={"mgsm": 200, "flores": 962, "ifeval": 491}, ...) -> dict` with `se_pilot_pooled, se_full, sde_m1, sde_m5, no_reach, margin=1`.
- Per-tau: a reader that rebuilds the `bw_*` columns for tau 1.5 and 2.0 from the stored `broken_words@2` rows (`by_tau`), so both run without rescoring.
- CLI: `scripts/table37.py power --items F... --out-dir D` (writes `sde.csv` and prints `SDE m=1: x.xx vs margin 1`), `scripts/table37.py table --items F... [--validation F] --out-dir D` (writes `table37.csv` and `table37.md`); `--tau 1.5|2.0`.

Tests: pooled estimate equals a hand DiD over three strata; a pair in two strata raises; null `bw_*` rows dropped and counted; `validation_status` at 0.80/0.60 inclusive, 0.7999 fails, None -> unvalidated; power on a synthetic single stratum: resized-draw SE within 3% of pilot SE x sqrt(50/200); tau 2.0 rows differ from tau 1.5 rows on a fixture with a word whose Zipf lies between; CLI writes both files.

- [ ] Steps: failing tests -> implement -> tests -> suite + ruff -> commit `feat(analysis): table 37 driver, power recompute and per-tau broken-word rows`.

### Task 7: FLORES cut (OD-74) shared by chrF++ and broken words

**Files:** Modify `src/dllm_planners/scoring/flores.py`, `metrics/words.py`, `metrics/broken_words_v2.py`, the doc comment `analysis/items.py:41-42`. Tests: `tests/unit/test_flores_scoring.py`, `tests/unit/test_broken_words_v2.py`.

**Interfaces:** `flores_cut(text: str) -> tuple[str, int, int]` (kept text and its start/end offsets: strip leading whitespace, cut at the first newline after it, strip the kept text); `flores_text` uses it. `cut_result(result, stop_ids, *, newline: bool)` in `metrics/words.py`: after the stop cut, also truncates tokens (drop tokens starting at or after `end`, keep a straddling token) and text; with the newline cut a length-stopped sample has no `cut_by_length` word. `broken_words@2` applies `newline=True` to FLORES items (ids start with `flores-`); `WORDS_STAMP` becomes `"letters+nlcut"`.

Tests: `"\n\nHola mundo"` -> `"Hola mundo"` (chrF++ and words); `"Hola mundo.\nAdemás explico"` counts only the first line's words for a FLORES item and all words for an MGSM item; a length-stopped FLORES sample cut by the newline has no `cut_by_length` word; 5 edge strings give the same kept text in both scorers.

- [ ] Steps: failing tests -> implement -> tests -> suite + ruff -> commit `fix(scoring): strip then cut FLORES outputs, and cut broken words at the newline too`.

### Task 8: Table 35 (fertility from the FLORES+ references)

**Files:** Create `src/dllm_planners/tokenization/fertility.py`, `scripts/fertility.py`. Test: `tests/unit/test_fertility.py`.

**Interfaces:** `word_token_stats(text: str, offsets: Sequence[tuple[int,int]]) -> WordTokenStats` (words = `\p{L}+` via `WordMap.from_offsets(..., "letters")`; a token goes to the word of its first letter; counts: words, tokens, word-assigned tokens, multi-token words, words without tokens); `fertility_table(sentences_by_lang, tokenizers, *, n_resamples=2000, seed=0) -> list[dict]` with columns of the T0.1 layout in `spec-final/shells.md` (read it) plus `tokenizer_id`, `revision`, `tokens_per_word_all` (primary), `tokens_per_word_assigned`, `pct_multi_token`, bootstrap CIs over sentences, and the es/en ratio. Tokenizers: `fast-dllm-v2-7b` (qwen2.5) and `llada-8b-instruct` at the pinned revisions in `configs/models.yaml`, `add_special_tokens=False`. Input: the 1012 FLORES+ devtest reference pairs from the built benchmark files under `datasets/gated/` (read the builder for the file names; never commit FLORES text). CLI: `scripts/fertility.py --out-dir results/comparison-final/checkpoint-0/tables` writes `35.csv` and `35.md`; a clear error when the gated files are missing.

Tests (fake tokenizer with hand offsets): "casa" as one token -> 1 word, 1 token, 0 multi-token; "casas" as "cas"+"as" -> multi-token 1; a leading-space token; punctuation tokens counted in all-tokens but not assigned; a token spanning two words goes to the first; digits are not words; CIs reproducible with seed 0.

- [ ] Steps: failing tests -> implement -> tests -> suite + ruff -> commit `feat(tokenization): table 35, tokens per word and multi-token words on FLORES+ references`.

### Task 9: Blinded annotation sheet across benchmarks and the table 36 reader

**Files:** Create `src/dllm_planners/analysis/annotation.py`, `analysis/table36.py`, `scripts/annotation_sheet.py`. Reuse `analysis/broken_words_v2.py` (`export_annotation_v2` internals) and `analysis/validation.py`. Test: `tests/unit/test_annotation_sheet.py`, `tests/unit/test_table36.py`.

**Interfaces:**
- `scripts/annotation_sheet.py --specs A.yaml B.yaml C.yaml --lang es|en --out-dir results/comparison-final/checkpoint-0/annotation [--tau 1.5] [--seed 0] [--top-up]`. Writes `annotation-<lang>.csv` (blinded: row id, word, context; no cell, no flag), `annotation-<lang>-second.csv` (blinded, the 100 double-labelled rows, shuffled independently), `annotation-<lang>-key.csv` (row id, experiment, model, setting, seed, item, flagged, subtype, multi_token, in_second), and `annotation-<lang>-SHORTFALL.txt` with `SHORTFALL lang=<l> flagged_requested=100 flagged_available=<n> missing=<m>` (always written, `missing=0` included).
- Sampling: flagged pool = words `broken_words@2` flags at tau 1.5 (single-token duplicates included); unflagged pool = unflagged words with >= 2 tokens; cells = (experiment, setting) in round-robin, seed 0; 100 flagged + 50 unflagged; second labeller = 50 of the flagged (seeded) + all 50 unflagged. `--top-up` appends new rows from more specs (checkpoint 1, k = 8) without changing existing row ids.
- `table36(labels_dir, key_dir) -> list[dict]`: reads `human_labels/annotation-<lang>-labels.csv` and `annotation-<lang>-second-labels.csv` (columns `row_id,label` with label in {broken, ok}); per language precision on the flagged rows with a plain Wilson 95% interval, Cohen's kappa on the double-labelled rows, recall the literal `"not estimated"`, `n_flagged`, `n_double`; no labels -> a row reading `"absent: no human labels"`. Uses `validation.py` Wilson and kappa.

Tests: 3 synthetic experiments x 3 settings, enough words -> 100 flagged + 50 unflagged, 100 second rows (50 + 50), sheet has no flag/cell column, key joins back every row; only 37 flagged available -> 37 flagged and the SHORTFALL line `missing=63`; round-robin balance across cells (counts differ by <= 1); seed reproducible; top-up keeps existing ids; table36 with hand labels -> known precision, Wilson bounds and kappa; no labels -> absent row; recall cell equals `not estimated`.

- [ ] Steps: failing tests -> implement -> tests -> suite + ruff -> commit `feat(analysis): blinded annotation sheet across benchmarks and table 36 reader`.

### Task 10: Checkpoint-0 pilot specs

**Files:** Create `configs/experiments/cp0-pilot-mgsm.yaml`, `cp0-pilot-flores.yaml`, `cp0-pilot-ifeval.yaml`; test `tests/unit/test_cp0_specs.py`.

Spec shape (one per benchmark; datasets `datasets/mgsm-cot-0shot-v1-pilot.jsonl` 512, `datasets/gated/flores-plus-devtest-v1-pilot.jsonl` 128, `datasets/ifeval-v1-pilot.jsonl` 1280; check the real file names): `seeds: [0]`, cells `fast-dllm-v2-7b` `rate: {kind: topk, k: [1, 4], engine: batched, batch: [16]}` and `rate: {kind: threshold, tau: [0.9], engine: batched, batch: [16]}`, no `limit`, a `description` naming the checkpoint and the batch-8 fallback.

Tests: per spec `name`, dataset, cap, seeds `(0,)`; 50 es + 50 en items and 50 pairs; slugs `["k1-b16", "k4-b16", "tau0.9-b16"]`; every cell model `fast-dllm-v2-7b`, engine `batched`, batch 16, grouping `co-reveal`, no limit; k values 1 and 4; tau 0.9; cell ids of MGSM and IFEval pinned (read them from `bench.py plan`); FLORES skipped when the gated file is absent; `bench.py plan` on MGSM and IFEval reports no problems.

- [ ] Steps: write specs and tests -> `uv run python scripts/bench.py plan` on each -> suite + ruff -> commit `feat(experiments): checkpoint-0 pilot specs`.

### Task 11: Docs and prompt-final edits (after Tasks 1-10)

**Files:** `ARCHITECTURE.md`, `AGENTS.md` (commands block, stay under 150 lines), `tests/README.md` if test folders changed, `specs/comparison_experiment/worker/prompt-final.md` (edits listed in research note section (g) plus Ciro decisions 1-9; Ciro reviews the diff before commit).

- [ ] Steps: draft the edits -> show Ciro the `prompt-final.md` diff -> commit `docs: launch-readiness tools in ARCHITECTURE and AGENTS; prompt-final matches the code`.
