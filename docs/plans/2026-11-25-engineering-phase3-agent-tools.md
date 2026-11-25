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

---

### Task 1: Chat runs visible to the read-only API, and a server info route

**Files:**
- Modify: `src/dllm_planners/serving/store.py` (`ServerStore(root, runs_dir: Path | None = None)`; default stays `root/"runs"`)
- Modify: `scripts/serve.py` (pass `runs_dir=args.runs_dir` to the store, so chat runs land where the viewer and `/api/runs` read)
- Modify: `src/dllm_planners/serving/routes.py` (`GET /api/chat/info` -> `{"model_key": ..., "max_batch": ...}`)
- Test: `tests/unit/serving/test_store.py`, `tests/unit/serving/test_routes.py`, `tests/unit/test_serve_script.py`

**Interfaces:**
- Produces: `ServerStore.runs_dir` may be outside `root`; `GET /api/chat/info`.

- [ ] **Step 1: Failing tests**
  - `test_runs_dir_can_be_outside_root`: `ServerStore(tmp/"chat", runs_dir=tmp/"runs")` writes the run under `tmp/runs/<run_id>/`, records under `tmp/chat/`.
  - `test_chat_runs_are_listed_by_the_read_only_api`: app with `runs_dir=tmp/"runs"` and a store sharing it; after one turn, `GET /api/runs` lists the run and `GET /api/runs/{run_id}/samples/{request_id}` returns 200.
  - `test_info_reports_the_model`: `GET /api/chat/info` == `{"model_key": "fast-dllm-v2-1.5b", "max_batch": 8}`.
  - `test_serve_chat_store_uses_runs_dir` (serve script, uvicorn patched): the service's `store.runs_dir == args.runs_dir`.
- [ ] **Step 2:** run, see them fail. **Step 3:** implement. **Step 4:** run, pass; full serving tests.
- [ ] **Step 5: Commit** `feat(serving): chat runs in the read-only runs dir, /api/chat/info`

### Task 2: HTTP client of the local server

**Files:**
- Create: `src/dllm_planners/agents/__init__.py`, `src/dllm_planners/agents/client.py`
- Test: `tests/unit/agents/test_client.py` (+ `tests/unit/agents/__init__.py`)
- Create: `tests/support/agent_fakes.py` — `make_server(tmp_path, backend=None) -> tuple[TestClient, Worker]` (phase 1 app with the fake backend, store sharing the API runs dir, worker started)

**Interfaces:**
- Produces:
  - `class ServerUnavailable(Exception)` and `class ServerError(Exception)` (non-2xx with the server's `detail`).
  - `class ServerClient(http: httpx.Client)`; `ServerClient.connect(base_url: str = "http://127.0.0.1:8000", timeout_s: float = 30) -> ServerClient`.
  - Methods: `info() -> dict`, `planners() -> dict`, `new_conversation() -> str`, `post_turn(cid: str, content: str, settings: dict, isolated: bool = False) -> str`, `wait_record(rid: str, *, poll_s: float = 0.2, timeout_s: float = 600) -> dict` (polls `GET /api/chat/requests/{rid}` while 202), `bundle(run_id: str, sample_id: str) -> dict`, `experiment(name: str) -> dict`.
  - `httpx.TransportError` -> `ServerUnavailable(f"cannot reach {base_url}: {exc}")`.

- [ ] **Step 1: Failing tests** (against `make_server`; `TestClient` is an `httpx.Client`):
  - `test_turn_roundtrip_returns_an_ok_record_and_its_bundle`
  - `test_invalid_settings_raise_server_error_with_detail` (max_new_tokens 50 -> `ServerError`, message contains "multiple of 32")
  - `test_unreachable_server_raises_server_unavailable` (`ServerClient.connect("http://127.0.0.1:9")`, `info()`)
  - `test_wait_record_times_out` (worker not started, `timeout_s=0.3` -> `TimeoutError`)
- [ ] **Steps 2–4:** fail, implement, pass.
- [ ] **Step 5: Commit** `feat(agents): HTTP client of the local chat server`

### Task 3: Tools, budget, tool specs and call log

**Files:**
- Create: `src/dllm_planners/agents/tools.py`
- Test: `tests/unit/agents/test_tools.py`

**Interfaces:**
- Consumes: `ServerClient` (Task 2); `metrics.broken_words.score_sample`.
- Produces:
  - `@dataclass Budget(max_generations: int = 20, max_gpu_s: float = 600.0)` with `used_generations`, `used_gpu_s`; GPU seconds of a generation = `finished_at - started_at` of its record.
  - Input models (pydantic, `extra="forbid"`): `GenerateInput(prompt: str, planner: Literal["threshold","topk","threshold-prefix"], tau: float | None = None, k: int | None = None, grouping: str = "co-reveal", max_new_tokens: int = 128, seed: int = 0, conversation_id: str | None = None)`, `RunRef(run_id: str, sample_id: str)`, `CompareInput(a: list[RunRef], b: list[RunRef])`, `ResultsInput(experiment: str)`, `NoInput()`.
  - `class ToolBox(client: ServerClient, budget: Budget, log_path: Path | None = None)` with one method per tool, each taking its input model and returning a dict:
    - `list_planners(NoInput)` -> server planners + `model_key` from `info()`.
    - `generate(GenerateInput)` -> `{"conversation_id", "request_id", "run_id", "sample_id", "text", "n_generated", "nfe_decode", "tokens_per_decode_forward", "gpu_s"}`; refuses with `error` when `used_generations >= max_generations` or `used_gpu_s >= max_gpu_s`, before any HTTP call.
    - `get_trace_summary(RunRef)` -> `{"n_steps_revealing", "reveals_per_step": {size: count}, "co_revealed_tokens", "content_tokens", "words_out", "forced_reveals", "mean_chosen_conf"}` from the bundle (`steps`, `summary`, `result.totals`).
    - `score_broken_words(RunRef)` -> the `kind == "sample"` row of `score_sample(bundle["result"], bundle["manifest"])`, keys kept as the scorer writes them, plus `"scorer"`.
    - `compare(CompareInput)` -> per side `{"n", "mean_tokens_per_decode_forward", "broken_word_rate"}` where the rate pools the scorer's OOV multi-token words over OOV-scored multi-token words; plus `"note": "exploratory, n = ..., no confidence intervals"`.
    - `read_results(ResultsInput)` -> `{"name", "status", "stale", "summary": [...]}` with each summary row reduced to `model`, `setting`, `n_samples`, `kept_tokens_per_reveal_fwd`, `oov_rate`, `oov_rate_lo`, `oov_rate_hi` (read those names from the report; drop missing ones).
    - `budget_status(NoInput)` -> used / max for both limits.
  - `ToolBox.call(name: str, arguments: dict) -> dict` — validates `arguments` with the tool's input model (pydantic `ValidationError` -> `{"error": "invalid arguments for <name>: ..."}`), runs it, maps `ServerUnavailable`/`ServerError`/`TimeoutError` to `{"error": ...}`, logs the call.
  - `TOOLS: tuple[ToolSpec, ...]` with `@dataclass(frozen=True) ToolSpec(name: str, description: str, input_model: type[BaseModel])` and `ToolSpec.json_schema() -> dict` (`input_model.model_json_schema()`). Descriptions say what the tool costs (GPU or not) and that numbers are exploratory.

- [ ] **Step 1: Failing tests** (via `make_server`):
  - `test_generate_returns_text_and_counters` and `test_generate_reuses_a_conversation`
  - `test_budget_refuses_generate_before_posting` (max_generations=1: second call -> error; server saw 1 turn) and `test_read_only_tools_work_after_the_budget_is_spent`
  - `test_generate_reports_a_backend_error` (`FakeBackend(fail_on={0})` -> error contains "fake failure")
  - `test_trace_summary_counts_reveals` (sum over `reveals_per_step` of size*count == reveals in the steps)
  - `test_score_broken_words_returns_the_sample_row`
  - `test_unknown_run_is_an_error_dict` (trace summary and score)
  - `test_compare_reports_n_and_note`
  - `test_read_results_reduces_rows` (experiment fixture via the read-only API's results dir: reuse the helper the API tests use for experiments, or write a minimal `report.json`)
  - `test_call_rejects_unknown_fields_and_wrong_types` (`{"prompt": "x", "planner": "pard"}` and an extra key -> error dict, nothing posted)
  - `test_unreachable_server_is_an_error_dict`
  - `test_every_call_is_logged` (log lines == calls, each with `tool`, `input`, `duration_s`, and `output` or `error`)
  - `test_tool_specs_have_schemas` (every `TOOLS` entry: name matches a `ToolBox` method, schema `type == "object"`)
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
  - `scripts/mcp_server.py --base-url URL [--log PATH] [--max-generations N] [--max-gpu-s S]` — stdio transport (`mcp.run()`), log default `runs/agent-tools/<UTC timestamp>.jsonl`.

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
