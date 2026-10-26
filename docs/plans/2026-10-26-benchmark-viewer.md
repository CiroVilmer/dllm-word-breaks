# Benchmark viewer v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Show each bench experiment's results and metrics in the viewer and compare its runs within the experiment. The views are:
- the list of experiments;
- one experiment, with a table, a rate-vs-parallelism chart and a paired-contrast forest plot;
- one prompt across all cells, with broken words highlighted;
- the existing sample viewer, with a sample selector.

The bench also writes one final result artifact.

**Architecture:**
- `aggregate` writes `results/<exp>/report.json`, and `bench.py run` finalizes (score + aggregate) when it ends.
- The local FastAPI gains read-only `/api/experiments` endpoints over `results/`, `configs/experiments/` and `datasets/` (ADR-0013).
- The Next.js app gains `/benchmarks` pages with hand-written SVG charts whose math lives in pure, tested modules.

**Tech Stack:** Python 3.11, FastAPI and pydantic (existing); Next.js 16, React and TypeScript (existing), `node --test`. No new dependencies.

**Spec:**
- `vault/10-research/investigations/2026-10-26-benchmark-viewer.md` (design);
- `vault/40-decisions/ADR-0013-api-read-scope-results.md` (scope).

## Global Constraints

- Ciro's decisions (2026-10-26):
  - v1 has exactly the four views above;
  - comparison happens only within an experiment;
  - charts are hand-written SVG (no chart library);
  - a fifth model hue is added to the design system;
  - Dream's seeds are shown as separate points, never averaged silently.
- The API stays read-only, binds to 127.0.0.1, and contains paths inside each root (`runs/`, `results/`, `configs/experiments/`, `datasets/`). Experiment names are validated with `RUN_ID_PATTERN`. Bad names give 400, unknown names 404, existing error classes in `api/errors.py`.
- Contracts: `report.json` carries `report_version: 1`. API response models live in `api/models.py`. After any API model change, regenerate `web/openapi.json` (`uv run python scripts/export_openapi.py`) and the web types (`pnpm --dir web gen:types`). The trace schema stays `trace/0`.
- Every displayed metric is labelled provisional (`broken_words@N`, `reviewed: false`), with its n and what its CI is: a prompt-clustered bootstrap for rates, a paired bootstrap for contrasts.
- Show both the token-level and the type-level rates.
- The UI is in Spanish (Spanish decimal comma) and the code in English. Respect `web/DESIGN.md` and `web/AGENTS.md`; read `web/node_modules/next/dist/docs/` before Next-specific code.
- The whole branch goes to one PR, because it contains contract changes. Never commit `runs/` or `results/*/metrics/`.

## Review Focus

1. A stale `report.json`, from an edited spec or a changed `cell_id`, must show a banner, never silently old numbers (`test_stale_report_is_flagged`).
2. Path traversal or bad names for experiments and prompts give 400 (`test_experiment_name_containment`).
3. Unscored and partial experiments render with clear states and no crash (`test_partial_and_unscored_experiments`, plus node tests for empty data).
4. Undefined CIs and paired rows with `status != ok` render as text, not as broken bars (`forest.test.ts`).
5. A one-sample CLI run hides the sample selector and behaves exactly as today.

---

### Task 1: Final result artifact (`report.json`) and finalize-on-run

**Files:**
- Create `src/dllm_planners/analysis/report.py`.
- Modify `analysis/aggregate.py` (write `report.json` after `summary.csv`/`paired.csv`; expose the per-sample rates).
- Modify `bench/execute.py` and `scripts/bench.py` (add `report <spec>`; `run` finalizes by default, `--no-report` opts out).
- Tests: `tests/integration/test_report.py`.

**Interfaces:**
- Produces `build_report(spec, ...) -> dict` and `write_report(results_dir, report) -> Path`, with these fields:
  - `report_version: 1`;
  - `experiment` {name, description, spec_path, spec_sha, dataset_name, dataset_sha, n_items, max_new_tokens, dtype};
  - `provenance` {scorer, generated_at, git_sha, dirty, cells: [{run_id, git_sha, dirty}]};
  - `cells[]` {cell_id, run_id, model, revision, setting, seed, tag, limit, total, done, scored};
  - `summary[]` and `paired[]`: the CSV rows as numbers or null;
  - `per_sample[]` {run_id, sample_id, n_kept, n_kept_fwds, n_words, oov_rate, oov_type_rate, dup_rate, combined_rate, combined_type_rate, kept_tokens_per_reveal_fwd};
  - `provisional` {metric, reviewed: false, notes[]}.
- Finalize runs after normal completion and after a `--max-hours` stop. A scoring error is printed and never fails `run`, so the exit status stays the decode's.

Steps:
- [ ] Write failing tests:
  - `test_report_matches_csv_rows`;
  - `test_report_has_per_sample_rates`;
  - `test_run_finalizes_and_swallows_scorer_errors`;
  - `test_report_marks_partial_cells`.
- [ ] Implement.
- [ ] Run the full suite and ruff.
- [ ] Re-run `score`+`aggregate` on the local smoke to produce `results/h001-smoke/report.json` (commit it).
- [ ] Commit: `feat(analysis): results report.json and finalize after bench run`.

### Task 2: API: experiments list and experiment report

**Files:**
- Create `src/dllm_planners/api/bench.py` (service).
- Modify `api/{models,routes,paths}.py` and `scripts/serve.py`: `--results-dir`, `--configs-dir` and `--datasets-dir`, defaulting to the repo roots.
- Tests: `tests/integration/test_api_bench.py`.

**Interfaces:**
- `GET /api/experiments -> list[ExperimentSummary]` with name, description, dataset_name, n_items, models[], n_cells, done, total, scored, has_paired, and `status` (`not_started | in_progress | complete | invalid_spec | orphan`).
- `GET /api/experiments/{exp} -> ExperimentReport`: the `report.json` content plus live cell progress and `stale`. When there is no report, the CSV fallback is used with `report_available: false` and an empty `per_sample`.
- Discovery is the union of the specs and the `results/*/` directories, cached by mtime. An invalid spec becomes an entry with `invalid_spec`, not a 500.

Steps:
- [ ] Write failing tests:
  - `test_lists_experiments_with_progress`;
  - `test_experiment_report_from_report_json`;
  - `test_csv_fallback_without_report`;
  - `test_stale_report_is_flagged`;
  - `test_invalid_spec_is_an_entry`;
  - `test_orphan_results`;
  - `test_experiment_name_containment`.
- [ ] Implement.
- [ ] Regenerate the OpenAPI file and the types.
- [ ] Run the drift tests.
- [ ] Commit.

### Task 3: API: prompts of an experiment and the sample selector

**Files:**
- Modify `api/bench.py` and `api/models.py`.
- Modify `api/service.py`: add `sample_ids` to the sample bundle.
- Tests in `tests/integration/test_api_bench.py` and `test_api_routes.py`.

**Interfaces:**
- `GET /api/experiments/{exp}/prompts -> list[PromptEntry]` {sample_id, preview, tags, n_cells_done}.
- `GET /api/experiments/{exp}/prompts/{sample_id} -> PromptCompare`:
  - the item text;
  - `cells[]` {run_id, model, setting, seed, tag, kept_text, totals, words[] | null};
  - `words[]` {char_start, char_end, word, oov, dup, co_revealed, pair_co_revealed, min_conf, pieces};
  - words are read from `results/<exp>/metrics/<run_id>.jsonl` through a per-file index keyed by (path, mtime, size), with `context` dropped.
- `SampleBundle.sample_ids: list[str]` (sorted).

Steps:
- [ ] Write failing tests:
  - `test_prompt_compare_cells_and_words`;
  - `test_prompt_words_null_when_unscored`;
  - `test_metrics_index_invalidates_on_change`;
  - `test_unknown_prompt_404`;
  - `test_sample_bundle_lists_sample_ids`.
- [ ] Implement.
- [ ] Regenerate the OpenAPI file and the types.
- [ ] Commit.

### Task 4: Web pure modules and API client

**Files:**
- Create `web/src/lib/bench/{scale,rateChart,forest,highlight,format}.ts`, each with its `*.test.ts`.
- Modify `web/src/lib/api/client.ts`.
- Modify `web/src/app/globals.css` and `web/DESIGN.md`: add `--run-4`, a fifth hue with the same lightness and chroma as the others, chosen far from the existing hues (295, 215, 10, 130) and from `amber`; it must meet the AA contrast test in `lib/theme/contrast.test.ts`.

**Interfaces:**
- Scales and ticks.
- Series per (model, tag, seed), sorted by realized tokens per step.
- Forest rows with undefined-CI and status handling.
- Text segmentation by `char_start`/`char_end` into highlighted spans: OOV, duplicate, co-revealed or not.
- Number formatting with the Spanish comma.

Steps:
- [ ] Write failing node tests for each module, including empty, null and overlapping cases.
- [ ] Implement.
- [ ] Run `pnpm --dir web test`, `lint` and `check:types`.
- [ ] Commit.

### Task 5: Pages: experiments list and experiment view

**Files:**
- Create `web/src/app/benchmarks/page.tsx` and `web/src/app/benchmarks/[exp]/page.tsx`.
- Create `web/src/components/bench/{ExperimentsList,SummaryTable,RateChart,ForestPlot,ProvisionalBadge}.tsx` with CSS modules.
- Add a "Benchmarks" item to the sidebar.

**Interfaces:**
- Consumes Tasks 2 and 4.
- States to render: empty, in progress, unscored, stale banner, and no paired rows.
- Each chart has an accessible table fallback.
- A rate selector switches among the five rates. Token and type rates are both available.

Steps:
- [ ] Write node tests for any new pure logic.
- [ ] Build the pages.
- [ ] Run `pnpm --dir web build`, `lint` and `test`.
- [ ] Do a visual check with screenshots against the smoke data: `serve.py` plus `pnpm dev`, then headless Edge or Chrome DevTools.
- [ ] Commit.

### Task 6: Prompt view, sample selector UI and docs

**Files:**
- Create `web/src/app/benchmarks/[exp]/prompts/[sampleId]/page.tsx`.
- Create `components/bench/PromptCompare.tsx`.
- Create `components/viewer/SampleSelector.tsx` and modify `RunViewer.tsx`.
- Update the docs: `ARCHITECTURE.md`, `web/README.md`, `web/AGENTS.md`, `README.md`/`README.en.md` (in sync), `tests/README.md`, `vault/55-runbooks/runbook-trace-viewer.md` (a short "Benchmarks" section).

**Interfaces:**
- The prompt page has previous/next prompt navigation.
- It shows one column per cell, with highlighted words and a legend.
- Each column links to `/runs/[runId]/[sampleId]`.
- The sample selector (previous/next and a dropdown) is hidden when a run has one sample.

Steps:
- [ ] Write node tests for the selector and highlight wiring.
- [ ] Build.
- [ ] Do a visual check with screenshots.
- [ ] Update the docs.
- [ ] Commit.
