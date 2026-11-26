# Engineering project, phase 3: agent tools and MCP server — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A small set of tools over the chat server and the read-only API, implemented once in
Python and exposed as an MCP server, so Claude Code (and, in phase 4, our own loop) can generate
with a chosen planner, inspect the trace, score broken words, compare runs and read committed
results, under a hard budget.

**Architecture:** New subpackage `src/dllm_planners/agents/`. `client.py` is a thin HTTP client of
the local server (the agent runs in its own process, spec phase 3 "Process layout"). `tools.py`
holds the tools: pydantic input models, plain functions returning JSON-ready dicts, a budget
enforced in code, and the tool specs (name, description, JSON schema) phase 4 will hand to a
model. `mcp_server.py` registers the same functions on an `mcp` v2 `MCPServer` (stdio).
Everything is tested on CPU against the phase 1 app with the fake backend.

**Tech Stack:** Python 3.11, httpx 0.28.1 (locked), FastAPI TestClient as the test transport,
`mcp` 2.3.0 (new dependency, approval required), the existing broken-word scorer.

**Spec:** `specs/engineering_project/2026-11-25-dllm-agent-server-design.md` (phase 3).
Research note: `vault/10-research/investigations/2026-11-25-dllm-agent-server.md` (MCP SDK row).

## Global Constraints

- Branch `fs/feat-agent-tools`, stacked on `fs/feat-serving-core` (PR #31). Its PR targets
  `main` after #31 merges; same gate: ADR-0015 accepted.
- New dependency `mcp==2.3.0` only after Franco approves it (AGENTS.md "Ask first"). Tasks 1–3
  need no new dependency; Task 4 does.
- Tools never call the model or decode loops directly: everything goes through HTTP to
  `127.0.0.1`.
- Tool results are JSON-serializable dicts. A tool never raises for a user-level problem
  (budget spent, unknown run, invalid settings): it returns `{"error": "<message>"}` so the agent
  can read it and react.
- Every tool call is logged (one JSON line: tool, input, output or error, duration) to a log file
  the caller chooses.
- Numbers produced by these tools are exploratory, never paper results (spec anti-goal). Tool
  descriptions say so.
- English code and docs; Conventional Commits; no AI co-author trailer; `uv run pytest` and
  `uv run ruff check src scripts tests` before each commit.

## Review Focus

1. The chat server is down or unreachable: every tool returns an `error` dict naming the URL, and
   the MCP server keeps running. (Task 2 test.)
2. The budget is spent mid-session: `generate` refuses before posting anything; read-only tools
   keep working. (Task 3 test.)
3. A generation fails on the server (backend error): `generate` returns the server's error text,
   not a timeout. (Task 3 test.)
4. `get_trace_summary` or `score_broken_words` on a run id that does not exist: `error` dict, no
   traceback. (Task 3 test.)
5. A tool input with an unknown field or a wrong type (a model's malformed call): rejected with a
   readable message before anything runs. (Task 3 and Task 4 tests.)
6. The MCP server restarts mid-session: the budget is rebuilt from the call log, not reset to
   zero. (Task 3 test.)
7. Comparing runs of different models (the chat serves the 1.5B, committed cp4 results are the
   7B): every result names its `model`, and `compare` refuses sides that mix models. (Task 3
   tests.)

## Deviations from the spec (record them in the session log under "Decisiones")

Reviewed by Franco 2026-11-25 (pasted review). Phase 4 must not assume the spec's versions:

- `compare` has no confidence intervals: it pools the same ratio the committed reports use
  (`kept_tokens_per_reveal_fwd` = sum `n_kept` / sum `n_kept_fwds`) and reports `n`. Agent runs are
  a handful of samples; `analysis/aggregate.py` works on whole experiments.
- No generic `score(run_ids, metric)`: one scorer, `score_broken_words` (`broken_words@1`).
- No `list_models`: one model per server; `list_planners` reports it.
- `budget_status` counts generations and GPU seconds, not agent tokens: there is no agent of our
  own yet (phase 4 adds its token count).
- Chat runs stay out of the read-only API's `runs/` (spec phase 1 left the layout to the builder):
  `bench/plan.py` `measured_wall_times` pools `wall_s` of every run under `runs/` by setting key,
  so chat runs there could change bench hour estimates. They are read through a chat route.

---

### Task 1: A bundle route for chat runs, and a server info route

**Files:**
- Modify: `src/dllm_planners/serving/routes.py` (`build_chat_router(service, tokenizers: TokenizerCache)`; new `GET /api/chat/requests/{rid}/bundle` and `GET /api/chat/info`)
- Modify: `src/dllm_planners/api/app.py` (pass the app's `TokenizerCache` to the chat router)
- Modify: `src/dllm_planners/serving/service.py` (`ChatService.max_batch` for the info route, read from the worker)
- Test: `tests/unit/serving/test_routes.py`

**Interfaces:**
- Produces:
  - `GET /api/chat/requests/{rid}/bundle` -> the read-only API's `SampleBundle` for the request's run, built with `api.service.load_sample(run_dir, rid, load_manifest(run_dir), tokenizers)` over `service.store.runs_dir`; 202 `{"status": "pending"}` while pending; 404 unknown; 409 `{"detail": <error>}` for an `error` record.
  - `GET /api/chat/info` -> `{"model_key": str, "max_batch": int}`.

- [ ] **Step 1: Failing tests**
  - `test_bundle_of_a_finished_request` (200, `result.sample_id == rid`, `steps` non-empty)
  - `test_bundle_of_a_failed_request_is_409` (`FakeBackend(fail_on={0})`)
  - `test_chat_runs_stay_out_of_the_api_runs_dir` (after a turn: `GET /api/runs` is `[]` and `bench.plan.measured_wall_times(api_runs_dir) == {}`)
  - `test_info_reports_the_model` (`{"model_key": "fast-dllm-v2-1.5b", "max_batch": 8}`)
- [ ] **Steps 2–4:** fail, implement, pass; all serving tests.
- [ ] **Step 5: Commit** `feat(serving): bundle and info routes for agent tools`

### Task 2: HTTP client of the local server

**Files:**
- Create: `src/dllm_planners/agents/__init__.py`, `src/dllm_planners/agents/client.py`
- Test: `tests/unit/agents/test_client.py` (+ `tests/unit/agents/__init__.py`)
- Create: `tests/support/agent_fakes.py` — `make_server(tmp_path, backend=None) -> tuple[TestClient, Worker]` (phase 1 app with the fake backend, chat store under `tmp_path/"chat"`, API runs dir `tmp_path/"runs"` kept separate, worker started)

**Interfaces:**
- Produces:
  - `class ServerUnavailable(Exception)` and `class ServerError(Exception)` (non-2xx with the server's `detail`).
  - `class ServerClient(http: httpx.Client)`; `ServerClient.connect(base_url: str = "http://127.0.0.1:8000", timeout_s: float = 30) -> ServerClient`.
  - Methods: `info() -> dict`, `planners() -> dict`, `new_conversation() -> str`, `post_turn(cid: str, content: str, settings: dict, isolated: bool = False) -> str`, `wait_record(rid: str, *, poll_s: float = 0.2, timeout_s: float = 600) -> dict` (polls `GET /api/chat/requests/{rid}` while 202; 600 s fits Claude Code's limits: about 28 h wall clock by default and a 30 min idle window for stdio servers [fuente: code.claude.com/docs/en/mcp, "Time limits on MCP tool calls", read through a summarizing fetch on 2026-11-25; re-check before relying on it]), `bundle(rid: str) -> dict` (chat route of Task 1), `experiment(name: str) -> dict` (`GET /api/experiments/{name}`), `experiment_prompts(name: str) -> list[dict]` (`GET /api/experiments/{name}/prompts`: `sample_id` and `tags`, the language is the tag `es` or `en`).
  - `httpx.TransportError` -> `ServerUnavailable(f"cannot reach {base_url}: {exc}")`.

- [ ] **Step 1: Failing tests** (against `make_server`; `TestClient` is an `httpx.Client`):
  - `test_turn_roundtrip_returns_an_ok_record_and_its_bundle` (via `bundle(rid)`)
  - `test_invalid_settings_raise_server_error_with_detail` (max_new_tokens 50 -> `ServerError`, message contains "multiple of 32")
  - `test_unreachable_server_raises_server_unavailable` (`ServerClient.connect("http://127.0.0.1:9")`, `info()`)
  - `test_wait_record_times_out` (worker not started, `timeout_s=0.3` -> `TimeoutError`)
- [ ] **Steps 2–4:** fail, implement, pass.
- [ ] **Step 5: Commit** `feat(agents): HTTP client of the local chat server`

### Task 3: Tools, budget, tool specs and call log

**Files:**
- Create: `src/dllm_planners/agents/tools.py`
- Test: `tests/unit/agents/test_tools.py`, `tests/integration/agents/test_read_results_cp4.py` (+ `__init__.py` files)

**Interfaces:**
- Consumes: `ServerClient` (Task 2); `metrics.broken_words.score_sample` (its `kind == "sample"` row carries `n_kept` and `n_kept_fwds`, the inputs of the report's `kept_tokens_per_reveal_fwd`).
- Produces:
  - `@dataclass Budget(max_generations: int = 20, max_gpu_s: float = 600.0)` with `used_generations`, `used_batch_gpu_s`.
    - `batch_gpu_s` of a generation = `finished_at - started_at` of its record: the wall time of the **whole batch**, charged in full to every request in it (conservative for a cap).
    - The check runs before each `generate`, so the last generation can go past `max_gpu_s` by one batch. Both facts are stated in the tool description.
    - `Budget.from_log(log_path, max_generations, max_gpu_s) -> Budget`: replays the call log's successful `generate` lines, so a restarted MCP server keeps the spent budget.
  - Input models (pydantic, `extra="forbid"`): `GenerateInput(prompt: str, planner: Literal["threshold","topk","threshold-prefix"], tau: float | None = None, k: int | None = None, grouping: str = "co-reveal", max_new_tokens: int = 128, seed: int = 0, conversation_id: str | None = None)`, `RequestRef(request_id: str)`, `CompareInput(a: list[str], b: list[str])` (request ids), `ResultsInput(experiment: str, by_language: bool = True)`, `NoInput()`.
  - `class ToolBox(client: ServerClient, budget: Budget, log_path: Path | None = None)`, one method per tool, each taking its input model and returning a dict. Every result that carries numbers names its `model`.
    - `list_planners(NoInput)` -> server planners and groupings + `model_key` from `info()`.
    - `generate(GenerateInput)` -> `{"model", "conversation_id", "request_id", "run_id", "text", "n_generated", "nfe_decode", "n_kept", "n_kept_fwds", "kept_tokens_per_reveal_fwd", "batch_gpu_s", "batch_peers"}`; `n_kept*` from `score_sample` on the bundle; refuses with `error` when the budget is spent, before any HTTP call.
    - `get_trace_summary(RequestRef)` -> `{"model", "n_steps_revealing", "reveals_per_step": {size: count}, "co_revealed_tokens", "content_tokens", "words_out", "forced_reveals", "mean_chosen_conf"}` from the bundle (`steps`, `summary`, `result.totals`).
    - `score_broken_words(RequestRef)` -> `{"model", **sample row}`: the `kind == "sample"` row of `score_sample(bundle["result"], bundle["manifest"])`, keys as the scorer writes them.
    - `compare(CompareInput)` -> per side `{"model", "n", "n_kept", "n_kept_fwds", "kept_tokens_per_reveal_fwd", "broken_word_rate"}`, both pooled as sum over sum (`kept_tokens_per_reveal_fwd` is the committed reports' definition and name; `broken_word_rate` pools the scorer's OOV multi-token words over OOV-scored multi-token words), plus `"note": "exploratory: n = ..., no confidence intervals"`. Refuses (`error`) when the requests of the two sides come from different models.
    - `read_results(ResultsInput)` -> `{"name", "status", "stale", "rows": [...]}`.
      - `by_language=True` (default): one row per (`model`, `setting`, `lang`) from the report's `per_sample` (`run_id` -> `model`, `setting` via `cells`; `sample_id` -> `lang` via `experiment_prompts` tags), with `n_samples`, `n_kept`, `n_kept_fwds`, `kept_tokens_per_reveal_fwd` = sum `n_kept` / sum `n_kept_fwds`.
      - `by_language=False`: the report's `summary` rows reduced to `model`, `setting`, `n_samples`, `kept_tokens_per_reveal_fwd`, `oov_rate`, `oov_rate_lo`, `oov_rate_hi` (drop names a report lacks), with `"lang": "pooled"`.
    - `budget_status(NoInput)` -> used / max for both limits, and the two caveats above.
  - `ToolBox.call(name: str, arguments: dict) -> dict` — validates `arguments` with the tool's input model (pydantic `ValidationError` -> `{"error": "invalid arguments for <name>: ..."}`), runs it, maps `ServerUnavailable` / `ServerError` / `TimeoutError` to `{"error": ...}`, logs the call (one JSON line: `tool`, `input`, `output` or `error`, `duration_s`).
  - `TOOLS: tuple[ToolSpec, ...]` with `@dataclass(frozen=True) ToolSpec(name: str, description: str, input_model: type[BaseModel])` and `ToolSpec.json_schema() -> dict`. Descriptions say whether the tool costs GPU, that numbers are exploratory, and, for `generate` and `budget_status`, the budget caveats.

- [ ] **Step 1: Failing tests** (via `make_server` unless noted):
  - `test_generate_returns_text_and_counters` (`kept_tokens_per_reveal_fwd == n_kept / n_kept_fwds`, `model == "fake"`) and `test_generate_reuses_a_conversation`
  - `test_budget_refuses_generate_before_posting` (max_generations=1: second call -> error; server saw 1 turn) and `test_read_only_tools_work_after_the_budget_is_spent`
  - `test_budget_is_rebuilt_from_the_log` (two generations logged; new `ToolBox` with `Budget.from_log` and max 2 refuses the next one)
  - `test_generate_reports_a_backend_error` (`FakeBackend(fail_on={0})` -> error contains "fake failure")
  - `test_trace_summary_counts_reveals` (sum of size*count over `reveals_per_step` == reveals in the steps)
  - `test_score_broken_words_returns_the_sample_row`
  - `test_unknown_request_is_an_error_dict` (trace summary and score)
  - `test_compare_pools_sum_over_sum` (two requests per side: equals sum/sum of their `n_kept`, `n_kept_fwds`; `note` names n)
  - `test_compare_refuses_mixed_models` (a side whose bundle manifest has another model key -> error)
  - `test_call_rejects_unknown_fields_and_wrong_types` (`{"prompt": "x", "planner": "pard"}` and an extra key -> error dict, nothing posted)
  - `test_unreachable_server_is_an_error_dict`
  - `test_every_call_is_logged`
  - `test_tool_specs_have_schemas` (every `TOOLS` entry: name matches a `ToolBox` method, schema `type == "object"`)
  - Integration, committed data: `test_read_results_reproduces_the_cp4_language_gap`. A `ServerClient` over `TestClient(create_app(...))` with the repo's own `results/`, `configs/experiments/` and `datasets/` (no chat). `read_results("cp4-dllm-mgsm")` returns, for setting `ptau0.9-b16`, `kept_tokens_per_reveal_fwd` 50522/28671 for `es` and 49159/21853 for `en` (the spec's 1.76 / 2.25, phase 4 evaluation), and `model == "fast-dllm-v2-7b"`.
- [ ] **Steps 2–4:** fail, implement, pass.
- [ ] **Step 5: Commit** `feat(agents): tools over the chat server with a hard budget`

### Task 4: MCP server and launcher (needs the `mcp` dependency)

**Files:**
- Modify: `pyproject.toml`, `uv.lock` (`uv add "mcp==2.3.0"`, only after approval)
- Create: `src/dllm_planners/agents/mcp_server.py`, `scripts/mcp_server.py`
- Test: `tests/unit/agents/test_mcp_server.py`

**Interfaces:**
- Consumes: `ToolBox`, `TOOLS` (Task 3).
- Produces:
  - `build_mcp_server(toolbox: ToolBox) -> MCPServer` — one MCP tool per `TOOLS` entry, same name and description; the tool body calls `toolbox.call(name, arguments)` and returns its dict (structured output). Check the SDK docs for how to register a tool from an existing function with a pydantic input model; if the decorator cannot take a prebuilt schema, register thin wrappers with the same typed parameters.
  - `scripts/mcp_server.py --base-url URL [--log PATH] [--max-generations N] [--max-gpu-s S]` — stdio transport (`mcp.run()`); log default `runs/agent-tools/calls.jsonl` (one file, so a restart rebuilds the budget from it with `Budget.from_log`).

- [ ] **Step 1: Failing tests** with the in-memory client (`async with Client(server, raise_exceptions=True)`, `@pytest.mark.anyio`, `anyio_backend` fixture returning `"asyncio"`):
  - `test_lists_every_tool` (names == `TOOLS` names)
  - `test_generate_over_mcp` (structured result has `text` and `run_id`)
  - `test_invalid_arguments_come_back_as_a_readable_result`
- [ ] **Steps 2–4:** fail, implement, pass. Then the whole suite.
- [ ] **Step 5: Docs**
  - `AGENTS.md` Commands: the `scripts/mcp_server.py` line, and how to register it in Claude Code: `claude mcp add dllm-tools -- uv run python scripts/mcp_server.py --base-url http://127.0.0.1:8000` (absolute path if needed, per the SDK's "real-host" page).
  - `ARCHITECTURE.md` codemap entry for `agents/`.
  - Research note: a "Fase 3" section with what was decided and the dependency added.
- [ ] **Step 6: Commit** `feat(agents): MCP server over the agent tools`

### Task 5: Final review, session log, PR

- [ ] Whole-branch review by a fresh reviewer (as in phase 1).
- [ ] `session-wrapup` skill.
- [ ] Push and open the PR (stacked on #31), listing what was tested on CPU and that Claude Code over MCP was not tried against a real model.
