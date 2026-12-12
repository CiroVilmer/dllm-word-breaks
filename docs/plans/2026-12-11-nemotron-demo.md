# Nemotron 3B and the Spanish LoRA in the demo: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Show Nemotron-Labs-Diffusion-3B and our ft-es LoRA adapters (M1, M2) in the engineering-project web app at the AI Fest (2026-12-12), base vs LoRA on the same Spanish item, with the speed numbers stated honestly.

**Architecture:** Phase 1 ships the existing Nemotron runs (no new GPU work: `gcloud auth` is expired tonight) as a self-contained demo archive `dllm-demo-runs-20261212-v3.tar.gz` that the current `main` already renders. Phase 1b relaxes `/api/compare` from "same model key" to "same base weights" and lets it take a chosen sample, so M0 and M2 play side by side on one timeline; it reaches the fest only if Ciro merges and pushes it. Phase 2 prepares (does not run) the L4 generation: a demo spec over Spanish prose and the fair B = 1 timing with M1 included. Phase 3 (serving Nemotron in the chat server, a speed panel) is design only.

**Tech Stack:** Python 3.11 + FastAPI + pydantic (API, `src/dllm_planners/api/`), pytest; Next.js 16 + TypeScript (`web/`), `node --test`; uv, pnpm; bench harness (`scripts/bench.py`, `scripts/ft_diagnostics.py`, `scripts/speed_report.py`).

**Spec:** `vault/10-research/investigations/2026-12-11-nemotron-demo.md` (options A-E, chosen phasing, fair speed design).

## Global Constraints

- Work on branch `cv/feat-nemotron-demo` (worktree `.claude/worktrees/nemotron-demo`). Never merge to `main` or push: Ciro decides in the morning.
- No GPU work tonight and no model download over 2 GB. Never run `scripts/bench.py run`, `pytest -m gpu` or anything that loads weights.
- Do not stop or restart the API on :8000 or the app on :3000 (Ciro's running demo). Test on ports 8011/8012 (API) and 3011 (app).
- Never `rm -rf runs/s004` or `runs/mcp-test` in the main checkout: they are junctions to `~/Documents/dllm-demo`.
- FLORES+ is gated: no FLORES+ run, dataset row or metric file goes into the archive.
- Run pytest from Git Bash (PowerShell picks WSL bash). While iterating, only the touched test files; the lead runs the full suite once at the end. Never two full suites at once.
- English in code, comments, commits (Conventional Commits, no AI co-author trailer). Spanish in vault notes, with `[medido]` / `[fuente: ...]` / `[hipótesis]` markers. No claim without its evidence.
- After an API model change: `uv run python scripts/export_openapi.py`, then `pnpm --dir web gen:types`; commit `web/openapi.json` and `web/src/lib/api/schema.d.ts` together (pytest and `pnpm check:types` fail on drift).
- Next 16: read `web/node_modules/next/dist/docs/` before touching Next code; `searchParams` is a promise the page awaits.

## Review Focus

1. A chosen `sample` missing from one of the runs: expect 404 naming the run, never a 500. (Task 2 test `test_compare_sample_missing_in_one_run_is_not_found`.)
2. Runs of different base weights (Fast-dLLM v2 1.5B vs 7B): still refused with 409. (Task 2 test `test_compare_refuses_different_base_weights`.)
3. Same weights, different modes (Nemotron diffusion vs `-ar`): accepted, and each column says which model it is. (Task 2 test `test_compare_accepts_adapter_runs_of_one_base`; Task 3 test on `runLabels`.)
4. An item view with more than 4 cells with output (all 11 of `ft-es-c1-mgsm-es`): the link takes the first 4 in spec order and says so. (Task 3 test `compareRunIds keeps the first four with output`.)
5. Old comparator links with no `sample` keep comparing the first sample. (Task 2 keeps the existing compare tests green; Task 3 test `compareHref without a sample has no sample param`.)

---

### Task 1: Demo archive v3 from existing runs (phase 1; the lead does it, no code)

**Files:**
- Create (outside git): staging `~/Documents/dllm-demo/v3/`, archive `~/Downloads/dllm-demo-runs-20261212-v3.tar.gz`, and inside the archive `DEMO-NEMOTRON.md` (launch command, what to show, the numbers with their labels).

- [ ] **Step 1:** Stage the v2 content (`runs/s004/`, `runs/mcp-test/`, `configs/walkthrough.yaml`) unchanged, from `~/Downloads/dllm-demo-runs-20261210-v2.tar.gz`.
- [ ] **Step 2:** Create `runs/aifest/`: a copy of `runs/s004/chat/runs/*` (so Corridas still lists the chat replies) plus these Nemotron runs, copied whole: `ft-es-c1-mgsm-es` cells M0, M1, M2 (`...-3b-ptau0.9-b32-s0`, `...-ft-m1-ptau0.9-b32-s0`, `...-ft-m2-ptau0.9-b32-s0`); `ft-es-c3-tau` M0 at τ 0.55, 0.7, 0.95; `nemo-a-mgsm` k4 and PARD τ 0.9. No FLORES+.
- [ ] **Step 3:** Copy only the matching rows files from `results/<exp>/metrics/` (same run ids, including `broken_words@2/` when present) to `results/<exp>/metrics/` in the staging tree.
- [ ] **Step 4:** Write `DEMO-NEMOTRON.md` (Spanish): extraction command; one launch command (`serve.py --runs-dir runs/aifest --chat-dir runs/s004/chat --agent-sessions-dir runs/s004/agent-sessions --persona-sessions-dir runs/s004/persona-sessions`); the URLs to show; the measured numbers with source and the "elegido, no típico" note for the cherry-picked items; what is not reviewed.
- [ ] **Step 5:** `tar czf` from the staging root; record size and sha256.
- [ ] **Step 6:** Verify like Franco would: extract into a clean checkout of `main` (a throwaway worktree), start the API on 8012 and the app on 3011 against it, and check with a headless browser: Corridas lists Nemotron runs; `/runs/<M2 run>/mgsm-es-0171` plays; `/benchmarks/ft-es-c1-mgsm-es/prompts/mgsm-es-0171` shows M0, M1, M2 with words; `/compare?runs=<c3 τ0.55>,<c3 τ0.7>,<c3 τ0.95>` plays; Chat, Agentes, Personas and Cómo funciona still load. Screenshots to the scratchpad.

### Task 2: `/api/compare` across one base model, on a chosen sample (phase 1b)

**Files:**
- Modify: `src/dllm_planners/api/service.py` (`compare`, `CONFIG_FIELDS`), `src/dllm_planners/api/models.py` (`CompareRow`), `src/dllm_planners/api/routes.py` (`compare_runs`)
- Regenerate: `web/openapi.json`, `web/src/lib/api/schema.d.ts`
- Test: `tests/integration/test_api_service.py`, `tests/integration/test_api_routes.py`

**Interfaces:**
- Produces: `compare(runs_dir: Path, run_ids: Sequence[str], sample_id: str | None = None) -> CompareResponse`; route `GET /api/compare?run_ids=a,b[&sample=<sample id>]`; `CompareRow.model_key: str` (the manifest's `model.key`); `"model.adapter"` appended to `CONFIG_FIELDS`, so `differing` lists it when adapters differ.
- Rule: runs are comparable when every run has the sample (the given one, else its own first sample), all share `f"{manifest.model.hf_id}@{manifest.model.revision}"` and the sample's prompt sha256 (`raw["prompt_sha256"]` or `prompt_sha256(raw["prompt_ids"])`). `/api/groups` and `group_key` do not change.

- [ ] **Step 1: Write the failing tests** (build fixture runs with the helpers the files already use):
  - `test_compare_accepts_adapter_runs_of_one_base`: runs `nemotron-labs-diffusion-3b` and `nemotron-labs-diffusion-3b-ft-m2` (same hf_id, revision, prompt; the second with a `model.adapter` block) → 2 rows, `rows[1].model_key == "nemotron-labs-diffusion-3b-ft-m2"`, `"model.key" in differing` and `"model.adapter" in differing`.
  - `test_compare_refuses_different_base_weights`: two runs with different `hf_id` and the same prompt → `Conflict`.
  - `test_compare_uses_the_requested_sample`: two runs with samples `s-0000` and `s-0001` (different prompts per sample, same across runs); `sample_id="s-0001"` → every row's `sample_id == "s-0001"` and `prompt_preview` is s-0001's.
  - `test_compare_sample_missing_in_one_run_is_not_found`: sample present in run A only → `NotFound` whose message contains run B's id.
  - Routes: `test_compare_route_passes_sample` (200, rows' sample id) and `test_compare_route_bad_sample_id_is_400` (`sample=../x` → 400).
- [ ] **Step 2:** Run `uv run pytest tests/integration/test_api_service.py tests/integration/test_api_routes.py -q` → the new tests fail.
- [ ] **Step 3:** Implement. A malformed `sample` (not `SAMPLE_ID_PATTERN`) raises `InvalidRequest`; a missing one `NotFound`. `prompt_preview` comes from the compared sample of the first run. Update the `compare` docstring and the route's OpenAPI description.
- [ ] **Step 4:** Run the two files again → all pass; `uv run ruff check src tests` and `uv run ruff format --check src tests` clean.
- [ ] **Step 5:** `uv run python scripts/export_openapi.py`; `pnpm --dir web gen:types`; `pnpm --dir web check:types` passes.
- [ ] **Step 6: Commit** — `git add src/dllm_planners/api tests/integration web/openapi.json web/src/lib/api/schema.d.ts && git commit -m "feat(api): compare runs of one base model on a chosen sample"`

### Task 3: Comparator links from the item view, model in the column labels (phase 1b)

**Files:**
- Modify: `web/src/lib/routes.ts` (`compareHref`), `web/src/lib/api/client.ts` (`compare`), `web/src/app/compare/page.tsx`, `web/src/lib/trace/planner.ts` (`runLabels`, `Labelled`), `web/src/lib/compare/metrics.ts` (`differingLabel`), `web/src/lib/bench/prompt.ts` (`compareRunIds`), `web/src/app/benchmarks/[exp]/prompts/[sampleId]/page.tsx`, `web/README.md`, `web/README.es.md`
- Test: `web/src/lib/routes.test.ts`, `web/src/lib/trace/planner.test.ts`, `web/src/lib/bench/prompt.test.ts`, `web/src/lib/compare/metrics.test.ts` (whichever exist; add cases there)

**Interfaces:**
- Consumes: Task 2's `sample` query param and `CompareRow.model_key`.
- Produces: `compareHref(runIds: readonly string[], sampleId?: string): string` (adds `sample` only when given); `client.compare(runIds: readonly string[], sampleId?: string)`; `compareRunIds(columns: readonly PromptColumn[], max = 4): string[]` (run ids of the columns with an output, in spec order, at most `max`); `runLabels` prefixes `"<model_key> · "` to every label when the rows carry two or more distinct `model_key` values (rows without `model_key` behave as today); `differingLabel("model.adapter")` returns `"adapter"` and `differingLabel("model.key")` keeps or gets a readable label.

- [ ] **Step 1: Write the failing tests:**
  - `compareHref without a sample has no sample param`: `compareHref(["a","b"]) === "/compare?runs=a%2Cb"`.
  - `compareHref with a sample`: `compareHref(["a","b"], "mgsm-es-0171") === "/compare?runs=a%2Cb&sample=mgsm-es-0171"`.
  - `runLabels names the model when models differ`: two rows, same planner, `model_key` `nemotron-labs-diffusion-3b` and `nemotron-labs-diffusion-3b-ft-m2` → labels start with those keys followed by `" · "`.
  - `runLabels unchanged for one model`: existing expectations hold when all `model_key` are equal.
  - `compareRunIds keeps the first four with output`: six columns, two without output → the first four with output, in order.
  - `differingLabel("model.adapter") === "adapter"`.
- [ ] **Step 2:** `pnpm --dir web test` → the new cases fail.
- [ ] **Step 3:** Implement. The compare page reads `sample` (a string, else none) from `searchParams` and passes it to `client.compare`. The item page renders, when `compareRunIds(columns).length >= 2`, a pill link "Comparar en el tiempo" to `compareHref(ids, prompt.sample_id)`, plus "(las primeras 4 celdas con salida)" when more than 4 have output. The comparator's own "No se puede comparar" notice already covers a refused set.
- [ ] **Step 4:** `pnpm --dir web test`, `pnpm --dir web lint`, `pnpm --dir web check:types` pass.
- [ ] **Step 5:** README: in "Comparar — Compare" (both languages) say that runs of one base model (with or without a LoRA adapter, or its AR mode) can be compared, on any sample via `?sample=`, and that the item view links there.
- [ ] **Step 6: Commit** — `git commit -m "feat(web): compare base and LoRA runs on one item from the item view"`

### Task 4: Phase 2 launch kit: demo spec over Spanish prose and the fair timing (prepared, not run)

**Files:**
- Create: `configs/experiments/demo-aifest-es.yaml`, `specs/aifest_demo/README.md`

**Interfaces:**
- Consumes: `datasets/es-handwritten-v1.jsonl` (50 Spanish chat prompts); `specs/paper_gaps/run_gpu.sh` (`GAPS_SPECS`, `GAPS_OUT`, `GAPS_DRY_RUN`, `GAPS_SHUTDOWN`); `scripts/ft_diagnostics.py timing --config`; `scripts/speed_report.py`.
- Produces: spec `demo-aifest-es` (name prefix `demo-`, no study); cells M0, M1, M2 at `threshold-prefix` τ 0.9 and M0, M2 at `topk` k = 4 (`co-reveal`), engine batched, batch 32, `max_new_tokens: 512`, seed 0, `langs: [es]` if the dataset needs it; description states "demo for the AI Fest, not paper data".

- [ ] **Step 1:** Write the spec, mirroring `configs/experiments/ft-es-c1-mgsm-es.yaml` (header comment: purpose, not paper data, the handwritten set is an agent draft without human review).
- [ ] **Step 2:** From the main checkout (it has `artifacts/ft-es/`), `uv run python scripts/bench.py plan <worktree>/configs/experiments/demo-aifest-es.yaml --check-prompts` prints "no problems" and an hour estimate; `GAPS_DRY_RUN=1 GAPS_SPECS="demo-aifest-es:1.0" GAPS_OUT=results/demo-aifest bash specs/paper_gaps/run_gpu.sh` prints the commands. Record both outputs.
- [ ] **Step 3:** Check `scripts/ft_diagnostics.py timing --help` and its `--config` parsing; write the exact timing command (configs: `nemotron-labs-diffusion-3b`, `nemotron-labs-diffusion-3b-ft-m1,lora_impl=merged-bf16`, `nemotron-labs-diffusion-3b-ft-m2,lora_impl=merged-bf16`, `nemotron-labs-diffusion-3b-ft-m2` (peft-fp32); `--passes 2 --batch-size 1`, on the demo spec and on `ft-es-c1-mgsm-es` with `--limit 50`), then `speed_report.py`. Validate the argument parsing without GPU if the script allows it (a refused run before GPU work is fine); never let it load weights.
- [ ] **Step 4:** Write `specs/aifest_demo/README.md` (English): VM steps for `cv-l4` (project `dllm-planners-baltasar`, us-central1-c): stop, `set-scheduling --max-run-duration=4h --instance-termination-action=STOP`, start; bundle `main..cv/feat-nemotron-demo` → `git fetch` on the VM; adapter check (`bench.py plan`); the `run_gpu.sh` line; the timing commands; bring-back tar of `runs/<spec runs>`, `results/demo-aifest-es`, `results/demo-aifest`; stop the VM; package as an add-on to the v3 archive. Budget: cap 4 h, within the 8 VM-hour budget of the handoff [hypothesis: from 2.4 s per sample at B = 32 and 4.4 s at B = 1].
- [ ] **Step 5: Commit** — `git commit -m "feat(configs): demo-aifest-es spec and the L4 launch kit for the demo runs"`

### Phase 3 (design only, after the fest)

- **Nemotron in the chat server.** Lift `nemotron_refusal` by keying the backend's cached adapter on `max_new_tokens` (or pinning one `max_new_tokens` per server), add the model key to `DecodeSettings.batch_key()`, and load M0/M1/M2 as one `PeftModel` with `load_adapter` + `set_adapter`, base through `disable_adapter` [sourced: PEFT docs, research note]; batches never mix adapters. Needs a decision on ADR-0015 (proposed) and a GPU at the venue.
- **Speed panel.** A `Chart` in `api/studies.py` over `results/ft-es/speed/phase2-b1/speed.csv` (and the demo timing once measured): s/sample and ratio to M0, with the B and n in the caption.
- **Personas and agent on Nemotron.** Follows from the chat server; personas in Spanish with `--planners` rotating base and LoRA.
